//! High-Performance Boolean Matrix Multiplication over Fp (2^61 - 2^26 + 1)
//!
//! This library implements various versions of matrix multiplication C = A * B,
//! where A is 8xK (Fp), B is KxN (boolean), and C is 8xN (Fp).
//!
//! Target Prime: P = 2^61 - 2^26 + 1
//! M (A.rows) is fixed at 8.

#![allow(non_snake_case)]

use std::alloc::{ self, Layout };
use std::ops::{ Deref, DerefMut };
use ark_ff::fields::{ Fp64, MontBackend, MontConfig };

// Goldilocks is used for comparison and testing.
#[derive(MontConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
pub struct FGoldilocksConfig;
pub type FGoldilocks = Fp64<MontBackend<FGoldilocksConfig, 1>>;

/// Module for field arithmetic (mod P).
pub mod field {
    use std::arch::x86_64::*;
    /// The prime modulus P = 2^61 - 2^26 + 1.
    pub const P: u64 = 0x1ffffffffc000001;
    /// Bitmask for 61 bits: 2^61 - 1.
    const MASK_61: u64 = 0x1fffffffffffffff;

    /// Modular Reduction (Scalar - Lazy)
    ///
    /// Input `x` can be > P, up to ~2^64
    /// Output is < 2^62. This allows for 2^2 additions before the
    /// next reduction.
    ///
    /// Reduction strategy: P = 2^61 - (2^26 - 1). So 2^61 = 2^26 - 1 (mod P).
    /// x = x_hi * 2^61 + x_lo
    /// x = x_hi * (2^26 - 1) + x_lo
    /// x = x_lo + (x_hi << 26) - x_hi
    #[inline(always)]
    pub fn reduce_lazy(x: u64) -> u64 {
        // x range: [0, 2^64) (assuming input is sum of some < 2^61 values)
        let hi = x >> 61; // hi range: [0, 2^3)
        let lo = x & MASK_61; // lo range: [0, 2^61)
        // (hi << 26) max: 2^3 * 2^26 = 2^29
        // lo max: ~2^61
        // (lo + (hi << 26)) max: ~2^61 + 2^29
        // res max: ~2^61 + 2^29. This is < 2^62.
        lo + (hi << 26) - hi
    }

    /// # Modular Reduction (Scalar - Strict)
    ///
    /// Output is strictly < 2^61.
    #[inline(always)]
    pub fn reduce(x: u64) -> u64 {
        // Perform two rounds of lazy reduction.
        // 1st round: x < ~2^64 -> res1 < 2^62
        let res1 = reduce_lazy(x);
        // 2nd round: res1 < 2^62 -> res2 < 2^61
        let res2 = reduce_lazy(res1);
        res2
    }

    /// AVX-512 accelerated reduction functions.
    pub mod avx512 {
        use super::*;

        // Check if AVX-512F is supported.
        #[inline(always)]
        pub fn has_avx512f() -> bool {
            is_x86_feature_detected!("avx512f")
        }

        /// # Modular Reduction (AVX-512 - Lazy)
        ///
        /// Vectorized version of `reduce_lazy`.
        /// Assumes AVX-512F is available (must be checked by caller).
        #[target_feature(enable = "avx512f")]
        pub unsafe fn reduce_lazy_avx512(v_x: __m512i) -> __m512i {
            // Constants for AVX-512 operations
            let v_mask_61 = _mm512_set1_epi64(MASK_61 as i64);
            // let hi = x >> 61;
            let v_hi = _mm512_srli_epi64(v_x, 61);
            // let lo = x & MASK_61;
            let v_lo = _mm512_and_si512(v_x, v_mask_61);
            // let hi_c1 = hi << 26;
            let v_hi_c1 = _mm512_slli_epi64(v_hi, 26);
            // let sub = hi_c1 - hi;
            let v_sub = _mm512_sub_epi64(v_hi_c1, v_hi);
            // res = lo + sub;
            _mm512_add_epi64(v_lo, v_sub)
        }

        /// Modular Reduction (AVX-512 - Strict)
        ///
        /// Vectorized version of `reduce`.
        /// Assumes AVX-512F+VL+BW+DQ (for mask ops) are available.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn reduce_avx512(v_x: __m512i) -> __m512i {
            // Run lazy reduction twice
            unsafe {
                let v_res1 = reduce_lazy_avx512(v_x);
                let v_res2 = reduce_lazy_avx512(v_res1);
                v_res2
            }
        }
    }
}

/// Helper struct for 64-byte aligned vectors.
/// Crucial for `_mm512_load_si512` / `_mm512_store_si512`.
#[repr(align(64))]
pub struct AlignedVec<T>(Vec<T>);

impl<T> AlignedVec<T> {
    fn new(size: usize) -> Self where T: Default + Clone {
        // This is a bit of a hack. `Vec`'s allocator *usually*
        // aligns to 64 bytes for large allocations, but to guarantee it,
        // we'd need to use `alloc::alloc` with a specific `Layout`.
        // For simplicity, we'll use `Vec` and assume it's good enough
        // for `_mm512_loadu_si512` (unaligned) or hope `load` works.
        // A more robust solution:
        let layout = Layout::from_size_align(size * std::mem::size_of::<T>(), 64).expect(
            "Failed to create layout"
        );

        let mut vec = if layout.size() == 0 {
            Vec::with_capacity(size) // Handle zero-sized case
        } else {
            unsafe {
                let ptr = alloc::alloc_zeroed(layout) as *mut T;
                if ptr.is_null() {
                    alloc::handle_alloc_error(layout);
                }
                Vec::from_raw_parts(ptr, size, size)
            }
        };
        // Initialize with default values
        vec.iter_mut().for_each(|v| {
            *v = T::default();
        });
        AlignedVec(vec)
    }
}

impl<T> Deref for AlignedVec<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for AlignedVec<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Module for matrix multiplication logic.
pub mod matmul {
    use super::field::*;
    use ark_ff::{ BigInteger, PrimeField };

    // A.rows is fixed at 8
    pub const CONST_M: usize = 8;

    /// Helper for indexing flat matrices
    #[inline(always)]
    pub fn idx(r: usize, c: usize, num_cols: usize) -> usize {
        r * num_cols + c
    }

    /// # Field Matrix * Boolean Matrix Multiplication
    /// Copied from https://github.com/Louhc/HyperPianist/blob/piop/subroutines/src/pcs/utils.rs#L138
    pub fn field_mat_mul_bool_mat<F: PrimeField>(
        a: &Vec<Vec<F>>,
        b: &Vec<Vec<bool>>
    ) -> Vec<Vec<F>> {
        let Mv = a.len();
        let K = a[0].len();
        let N = b[0].len();
        assert_eq!(K, b.len());

        let c: Vec<Vec<u128>> = (0..Mv)
            .map(|i|
                (0..K)
                    .map(
                        |j|
                            u64::from_le_bytes(
                                a[i][j].into_bigint().to_bytes_le().try_into().unwrap()
                            ) as u128
                    )
                    .collect::<Vec<_>>()
            )
            .collect::<Vec<_>>();

        let mut res = (0..Mv).map(|_| vec![0u128; N]).collect::<Vec<_>>();

        for k_base in 0..K {
            for j in 0..N {
                if b[k_base][j] {
                    for i in 0..Mv {
                        res[i][j] = res[i][j] + c[i][k_base];
                    }
                }
            }
        }

        (0..CONST_M)
            .map(|i| (0..N).map(|k| F::from(res[i][k])).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    }

    /// # Naive MatMul (A * B)
    ///
    /// Used to verify correctness.
    /// Uses u128 for accumulation and standard % operator.
    pub fn matmul_naive(
        A: &Vec<u64>, // 8 x K
        B: &Vec<u8>, // K x N (boolean, 0 or 1)
        C: &mut Vec<u64>, // 8 x N
        K: usize,
        N: usize
    ) {
        C.fill(0);
        for i in 0..CONST_M {
            // 0..8
            for j in 0..N {
                let mut sum: u128 = 0;
                for k in 0..K {
                    // C[i][j] = sum_k(A[i][k] * B[k][j])
                    if B[idx(k, j, N)] != 0 {
                        sum += A[idx(i, k, K)] as u128;
                    }
                }
                C[idx(i, j, N)] = (sum % (P as u128)) as u64;
            }
        }
    }

    /// # Naive MatMul (AT * B)
    ///
    /// Used to verify correctness of the transposed version.
    pub fn matmul_naive_t(
        AT: &Vec<u64>, // K x 8
        B: &Vec<u8>, // K x N
        C: &mut Vec<u64>, // 8 x N
        K: usize,
        N: usize
    ) {
        C.fill(0);
        for i in 0..CONST_M {
            // 0..8
            for j in 0..N {
                let mut sum: u128 = 0;
                for k in 0..K {
                    if B[idx(k, j, N)] != 0 {
                        // Access AT[k][i]
                        sum += AT[idx(k, i, CONST_M)] as u128;
                    }
                }
                C[idx(i, j, N)] = (sum % (P as u128)) as u64;
            }
        }
    }

    /// # MatMul u64 V1 (A * B)
    ///
    /// and accesses A (8xK) directly.
    /// This has poor cache performance for A.
    pub fn matmul_v1_scalar(
        A: &Vec<u64>, // 8 x K
        B: &Vec<u8>, // K x N
        C: &mut Vec<u64>, // 8 x N
        K: usize,
        N: usize
    ) {
        C.fill(0);

        // We must reduce intermittently to avoid u64 overflow.
        // We can safely add 8 values < 2^61 to a sum < 2^64
        const UNROLL_K: usize = 8;

        for k_base in (0..K).step_by(UNROLL_K) {
            let k_end = (k_base + UNROLL_K).min(K);
            for j in 0..N {
                // Load C[0..7][j] into registers (conceptually)
                let mut c_regs = [0u64; 8];
                for i in 0..8 {
                    c_regs[i] = C[idx(i, j, N)];
                }
                for k in k_base..k_end {
                    if B[idx(k, j, N)] != 0 {
                        // Poor cache locality: Accessing 8 different rows of A
                        // A[0][k], A[1][k], ..., A[7][k]
                        c_regs[0] += A[idx(0, k, K)];
                        c_regs[1] += A[idx(1, k, K)];
                        c_regs[2] += A[idx(2, k, K)];
                        c_regs[3] += A[idx(3, k, K)];
                        c_regs[4] += A[idx(4, k, K)];
                        c_regs[5] += A[idx(5, k, K)];
                        c_regs[6] += A[idx(6, k, K)];
                        c_regs[7] += A[idx(7, k, K)];
                    }
                }
                // Reduce and store back
                for i in 0..8 {
                    C[idx(i, j, N)] = reduce(c_regs[i]);
                }
            }
        }
    }

    /// # MatMul u64 V2 (AT * B)
    ///
    /// This version uses the loop order (k, j, i)
    /// but operates on A-Transposed (AT, Kx8).
    /// This has better cache performance for AT.
    pub fn matmul_v2_scalar(
        AT: &Vec<u64>, // K x 8
        B: &Vec<u8>, // K x N
        C: &mut Vec<u64>, // 8 x N
        K: usize,
        N: usize
    ) {
        C.fill(0);
        const UNROLL_K: usize = 8;
        for k_base in (0..K).step_by(UNROLL_K) {
            let k_end = (k_base + UNROLL_K).min(K);
            for j in 0..N {
                // Load C[0..7][j]
                let mut c_regs = [0u64; 8];
                for i in 0..8 {
                    c_regs[i] = C[idx(i, j, N)];
                }
                for k in k_base..k_end {
                    if B[idx(k, j, N)] != 0 {
                        // Better cache locality: Accessing one row of AT
                        // AT[k] = (A[0][k], A[1][k], ..., A[7][k])
                        let a_col = &AT[k * CONST_M..k * CONST_M + 8]; // k*8
                        c_regs[0] += a_col[0];
                        c_regs[1] += a_col[1];
                        c_regs[2] += a_col[2];
                        c_regs[3] += a_col[3];
                        c_regs[4] += a_col[4];
                        c_regs[5] += a_col[5];
                        c_regs[6] += a_col[6];
                        c_regs[7] += a_col[7];
                    }
                }
                // Reduce and store back
                for i in 0..8 {
                    C[idx(i, j, N)] = reduce(c_regs[i]);
                }
            }
        }
    }

    pub fn matmul_v5_scalar(
        AT: &Vec<Vec<u64>>, // K x 8
        B: &Vec<Vec<u8>> // K x N
    ) -> Vec<Vec<u64>> {
        let K = AT.len(); // number of rows in AT
        let N = B[0].len(); // number of columns in B
        assert_eq!(AT[0].len(), CONST_M); // AT should have 8 columns
        assert_eq!(B.len(), K); // B should have K rows

        // C is 8 x N
        let mut C: Vec<Vec<u64>> = vec![vec![0u64; N]; CONST_M];
        // Initialize C with zeros
        C.resize_with(CONST_M, || vec![0u64; N]);
        for row in C.iter_mut() {
            row.resize(N, 0);
            row.fill(0);
        }

        for k in 0..K {
            for j in 0..N {
                if B[k][j] != 0 {
                    for i in 0..CONST_M {
                        C[i][j] += AT[k][i];
                    }
                }
            }
        }
        C
    }

    /// AVX-512 accelerated matrix multiplication.
    pub mod avx512 {
        use super::*;
        use super::super::field::avx512::*;
        use std::arch::x86_64::*;
        use super::super::AlignedVec;

        /// # MatMul u64 V2 (AT * B) - AVX-512 Version
        ///
        /// This implements the optimized algorithm using AVX-512.
        ///
        /// - Uses `AT` (Kx8) for cache-efficient loads.
        /// - Loads `AT[k]` (a full column of A) into one `__m512i` register.
        /// - Processes 8 `j` columns (of C) at a time to utilize vector registers.
        /// - Avoids `if` statements using mask.
        /// - Accumulates in 32 registers, reducing memory traffic.
        /// - Uses a transposed `CT` (Nx8) for efficient C accumulation.
        ///
        /// This function is `unsafe` as it requires manual AVX-512 calls
        /// and assumes `target-cpu=native` (or AVX-512F) is enabled.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn matmul_v2_avx512(
            AT: &AlignedVec<u64>, // K x 8 (64-byte aligned)
            B: &Vec<u8>, // K x N
            CT: &mut AlignedVec<u64>, // 8 x N (output)
            K: usize,
            N: usize
        ) {
            CT.fill(0);

            // We have 32 AVX-512 registers.
            // Let's unroll the `j` loop by 4. (Zen 5 has 4 AVX ADD ALUs)
            // We'll use 4 registers for v_c_j, 4 for masks, 1 for v_a_k.
            // This leaves plenty of registers.
            const UNROLL_J: usize = 4;
            // Unroll K for reduction, same as scalar
            const UNROLL_K: usize = 8;

            unsafe {
                // let v_zero = _mm512_setzero_si512();

                for j_base in (0..N).step_by(UNROLL_J) {
                    // Pre-load 4 C-column accumulators
                    let mut v_c_regs: [__m512i; UNROLL_J] = [
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 0, 0, CONST_M)) as *const _),
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 1, 0, CONST_M)) as *const _),
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 2, 0, CONST_M)) as *const _),
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 3, 0, CONST_M)) as *const _),
                    ];

                    for k_base in (0..K).step_by(UNROLL_K) {
                        let k_end = (k_base + UNROLL_K).min(K);

                        for k in k_base..k_end {
                            // Load one full column of A (row of AT)
                            // This is broadcast and used for all 4 `j` accumulators
                            let v_a_k = _mm512_load_si512(AT.as_ptr().add(k * CONST_M) as *const _);
                            // Fetch B[k][j] booleans
                            let b_row = &B[idx(k, j_base, N)..];
                            // Create masks: -1 (0xFF...FF) if true, 0 if false
                            // This avoids branching.
                            let m0 = -((b_row[0] != 0) as i64) as u64;
                            let m1 = -((b_row[1] != 0) as i64) as u64;
                            let m2 = -((b_row[2] != 0) as i64) as u64;
                            let m3 = -((b_row[3] != 0) as i64) as u64;
                            let v_m0 = _mm512_set1_epi64(m0 as i64);
                            let v_m1 = _mm512_set1_epi64(m1 as i64);
                            let v_m2 = _mm512_set1_epi64(m2 as i64);
                            let v_m3 = _mm512_set1_epi64(m3 as i64);
                            // v_a_to_add = v_a_k & v_m
                            // This is 0 if B[k][j] was false, or v_a_k if true.
                            let v_a0 = _mm512_and_si512(v_a_k, v_m0);
                            let v_a1 = _mm512_and_si512(v_a_k, v_m1);
                            let v_a2 = _mm512_and_si512(v_a_k, v_m2);
                            let v_a3 = _mm512_and_si512(v_a_k, v_m3);
                            // v_c = v_c + v_a_to_add
                            // 4 parallel ADD instructions (good for Zen 5)
                            v_c_regs[0] = _mm512_add_epi64(v_c_regs[0], v_a0);
                            v_c_regs[1] = _mm512_add_epi64(v_c_regs[1], v_a1);
                            v_c_regs[2] = _mm512_add_epi64(v_c_regs[2], v_a2);
                            v_c_regs[3] = _mm512_add_epi64(v_c_regs[3], v_a3);
                        }
                        // Store back to CT (or reduce)
                        // We accumulated UNROLL_K (4) values. This is safe.
                        // Now reduce and store.
                        v_c_regs[0] = reduce_avx512(v_c_regs[0]);
                        v_c_regs[1] = reduce_avx512(v_c_regs[1]);
                        v_c_regs[2] = reduce_avx512(v_c_regs[2]);
                        v_c_regs[3] = reduce_avx512(v_c_regs[3]);
                    }
                    // Store the 4 C-column accumulators back to CT
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 0, 0, CONST_M)) as *mut _,
                        v_c_regs[0]
                    );
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 1, 0, CONST_M)) as *mut _,
                        v_c_regs[1]
                    );
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 2, 0, CONST_M)) as *mut _,
                        v_c_regs[2]
                    );
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 3, 0, CONST_M)) as *mut _,
                        v_c_regs[3]
                    );
                }
            }
        }

        /// MatMul u64 V3 (AT * B) - AVX-512 Version
        ///
        /// This implements the optimized algorithm using AVX-512.
        ///
        /// - Uses `AT` (Kx8) for cache-efficient loads.
        /// - Loads `AT[k]` (a full column of A) into one `__m512i` register.
        /// - Processes 8 `j` columns (of C) at a time to utilize vector registers.
        /// - Avoids `if` statements using mask.
        /// - Accumulates in 32 registers, reducing memory traffic.
        /// - Uses a transposed `CT` (Nx8) for efficient C accumulation.
        ///
        /// This function is `unsafe` as it requires manual AVX-512 calls
        /// and assumes `target-cpu=native` (or AVX-512F) is enabled.
        #[target_feature(enable = "avx512f", enable = "avx512vl")]
        pub unsafe fn matmul_v3_avx512(
            AT: &AlignedVec<u64>, // K x 8 (64-byte aligned)
            B: &Vec<u8>, // K x N
            CT: &mut Vec<u64>, // N x 8 (output)
            K: usize,
            N: usize
        ) {
            CT.fill(0);
            // We have 32 AVX-512 registers.
            // Let's unroll the `j` loop by 4. (Zen 5 has 4 AVX ADD ALUs)
            // We'll use 4 registers for v_c_j, 4 for masks, 1 for v_a_k.
            // This leaves plenty of registers.
            const UNROLL_J: usize = 4;
            // Unroll K for reduction, same as scalar
            const UNROLL_K: usize = 8;

            unsafe {
                // let v_zero = _mm512_setzero_si512();
                for j_base in (0..N).step_by(UNROLL_J) {
                    // Pre-load 4 C-column accumulators
                    let mut v_c_regs: [__m512i; UNROLL_J] = [
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 0, 0, CONST_M)) as *const _),
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 1, 0, CONST_M)) as *const _),
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 2, 0, CONST_M)) as *const _),
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 3, 0, CONST_M)) as *const _),
                    ];
                    for k_base in (0..K).step_by(UNROLL_K) {
                        let k_end = (k_base + UNROLL_K).min(K);
                        // unroll this loop
                        for k in k_base..k_end {
                            // Load one full column of A (row of AT)
                            let v_a_k = _mm512_load_si512(AT.as_ptr().add(k * CONST_M) as *const _);
                            // Create masks: -1 (0xFF...FF) if true, 0 if false
                            // This avoids branching.
                            let b0 = B[idx(k, j_base, N)];
                            let b1 = B[idx(k, j_base + 1, N)];
                            let b2 = B[idx(k, j_base + 2, N)];
                            let b3 = B[idx(k, j_base + 3, N)];
                            let m0 = !b0.wrapping_sub(1);
                            let m1 = !b1.wrapping_sub(1);
                            let m2 = !b2.wrapping_sub(1);
                            let m3 = !b3.wrapping_sub(1);
                            let m0 = _cvtu32_mask8(m0.into());
                            let m1 = _cvtu32_mask8(m1.into());
                            let m2 = _cvtu32_mask8(m2.into());
                            let m3 = _cvtu32_mask8(m3.into());
                            // 4 parallel ADD instructions (good for Zen 5)
                            v_c_regs[0] = _mm512_mask_add_epi64(
                                v_c_regs[0],
                                m0,
                                v_c_regs[0],
                                v_a_k
                            );
                            v_c_regs[1] = _mm512_mask_add_epi64(
                                v_c_regs[1],
                                m1,
                                v_c_regs[1],
                                v_a_k
                            );
                            v_c_regs[2] = _mm512_mask_add_epi64(
                                v_c_regs[2],
                                m2,
                                v_c_regs[2],
                                v_a_k
                            );
                            v_c_regs[3] = _mm512_mask_add_epi64(
                                v_c_regs[3],
                                m3,
                                v_c_regs[3],
                                v_a_k
                            );
                        }
                        // Store back to CT (or reduce)
                        // We accumulated UNROLL_K (8) values. This is safe.
                        // Now reduce and store.
                        v_c_regs[0] = reduce_avx512(v_c_regs[0]);
                        v_c_regs[1] = reduce_avx512(v_c_regs[1]);
                        v_c_regs[2] = reduce_avx512(v_c_regs[2]);
                        v_c_regs[3] = reduce_avx512(v_c_regs[3]);
                    }
                    // Store the 4 C-column accumulators back to CT
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 0, 0, CONST_M)) as *mut _,
                        v_c_regs[0]
                    );
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 1, 0, CONST_M)) as *mut _,
                        v_c_regs[1]
                    );
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 2, 0, CONST_M)) as *mut _,
                        v_c_regs[2]
                    );
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 3, 0, CONST_M)) as *mut _,
                        v_c_regs[3]
                    );
                }
            }
        }

        macro_rules! unroll_k_iteration {
            (
                $k_base:expr,
                $AT:expr,
                $B:expr,
                $j_base:expr,
                $N:expr,
                $M:expr,
                $v_c_regs:expr,
                $i:expr
            ) => {
        // Load AT column
        let v_a_k = _mm512_load_si512($AT.as_ptr().add(($k_base + $i) * $M) as *const _);
        
        // Load and process B elements
        let b0 = $B[idx($k_base + $i, $j_base, $N)];
        let b1 = $B[idx($k_base + $i, $j_base + 1, $N)];
        let b2 = $B[idx($k_base + $i, $j_base + 2, $N)];
        let b3 = $B[idx($k_base + $i, $j_base + 3, $N)];
        
        // Create masks
        let m0 = !b0.wrapping_sub(1);
        let m1 = !b1.wrapping_sub(1);
        let m2 = !b2.wrapping_sub(1);
        let m3 = !b3.wrapping_sub(1);
        let m0 = _cvtu32_mask8(m0.into());
        let m1 = _cvtu32_mask8(m1.into());
        let m2 = _cvtu32_mask8(m2.into());
        let m3 = _cvtu32_mask8(m3.into());
        
        // Perform masked additions
        $v_c_regs[0] = _mm512_mask_add_epi64($v_c_regs[0], m0, $v_c_regs[0], v_a_k);
        $v_c_regs[1] = _mm512_mask_add_epi64($v_c_regs[1], m1, $v_c_regs[1], v_a_k);
        $v_c_regs[2] = _mm512_mask_add_epi64($v_c_regs[2], m2, $v_c_regs[2], v_a_k);
        $v_c_regs[3] = _mm512_mask_add_epi64($v_c_regs[3], m3, $v_c_regs[3], v_a_k);
            };
        }

        #[target_feature(enable = "avx512f", enable = "avx512vl")]
        pub unsafe fn matmul_v4_avx512(
            AT: &AlignedVec<u64>, // K x 8 (64-byte aligned)
            B: &Vec<u8>, // K x N
            CT: &mut Vec<u64>, // N x 8 (output)
            K: usize,
            N: usize
        ) {
            CT.fill(0);
            // We have 32 AVX-512 registers.
            // Let's unroll the `j` loop by 4. (Zen 5 has 4 AVX ADD ALUs)
            // We'll use 4 registers for v_c_j, 4 for masks, 1 for v_a_k.
            // This leaves plenty of registers.
            const UNROLL_J: usize = 4;
            // Unroll K for reduction, same as scalar
            const UNROLL_K: usize = 8;

            unsafe {
                // let v_zero = _mm512_setzero_si512();
                for j_base in (0..N).step_by(UNROLL_J) {
                    // Pre-load 4 C-column accumulators
                    let mut v_c_regs: [__m512i; UNROLL_J] = [
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 0, 0, CONST_M)) as *const _),
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 1, 0, CONST_M)) as *const _),
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 2, 0, CONST_M)) as *const _),
                        _mm512_load_si512(CT.as_ptr().add(idx(j_base + 3, 0, CONST_M)) as *const _),
                    ];
                    for k_base in (0..K).step_by(UNROLL_K) {
                        for i in 0..4 {
                            unroll_k_iteration!(
                                k_base,
                                AT,
                                B,
                                j_base,
                                N,
                                CONST_M,
                                v_c_regs,
                                i * 2 + 0
                            );
                            unroll_k_iteration!(
                                k_base,
                                AT,
                                B,
                                j_base,
                                N,
                                CONST_M,
                                v_c_regs,
                                i * 2 + 1
                            );
                        }

                        // Store back to CT (or reduce)
                        // We accumulated UNROLL_K (8) values. This is safe.
                        // Now reduce and store.
                        v_c_regs[0] = reduce_avx512(v_c_regs[0]);
                        v_c_regs[1] = reduce_avx512(v_c_regs[1]);
                        v_c_regs[2] = reduce_avx512(v_c_regs[2]);
                        v_c_regs[3] = reduce_avx512(v_c_regs[3]);
                    }
                    // Store the 4 C-column accumulators back to CT
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 0, 0, CONST_M)) as *mut _,
                        v_c_regs[0]
                    );
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 1, 0, CONST_M)) as *mut _,
                        v_c_regs[1]
                    );
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 2, 0, CONST_M)) as *mut _,
                        v_c_regs[2]
                    );
                    _mm512_store_si512(
                        CT.as_mut_ptr().add(idx(j_base + 3, 0, CONST_M)) as *mut _,
                        v_c_regs[3]
                    );
                }
            }
        }
    }
}

/// # Task 6: Testing (Correctness and Performance)
#[cfg(test)]
mod tests {
    use super::*;
    use super::field::{ P, reduce, reduce_lazy };
    use super::matmul::*;
    use rand::{ Rng, rng as rng_fn };
    use std::time::Instant;
    use ark_ff::{ BigInteger, PrimeField, UniformRand };
    use ark_poly::{ EvaluationDomain, Radix2EvaluationDomain };
    use ark_std::test_rng;

    // Use smaller dimensions for testing correctness
    const K_TEST: usize = 1 << 8;
    const N_TEST: usize = 1 << 8;
    const M_TEST: usize = matmul::CONST_M; // Fixed at 8

    // Use smaller dimensions for benchmarking
    const K_BENCH: usize = 1 << 15;
    const N_BENCH: usize = 1 << 15;
    const M_BENCH: usize = matmul::CONST_M; // Fixed at 8

    /// Helper to create test matrices
    fn setup_matrices(K: usize, N: usize) -> (Vec<u64>, AlignedVec<u64>, Vec<u8>) {
        let mut rng = rng_fn();

        // A (8 x K)
        let mut A = vec![0u64; M_BENCH * K];
        for val in A.iter_mut() {
            *val = rng.random_range(0..P);
        }

        // AT (K x 8)
        let mut AT = AlignedVec::new(K * M_BENCH);
        for i in 0..M_BENCH {
            for k in 0..K {
                AT[k * M_BENCH + i] = A[i * K + k];
            }
        }

        // B (K x N), boolean
        let mut B = vec![0u8; K * N];
        for val in B.iter_mut() {
            *val = rng.random_bool(0.5) as u8; // 50% density
        }

        (A, AT, B)
    }

    // Helper function to create random 2D matrices
    fn setup_matrices_2d(
        m: usize,
        k: usize,
        n: usize
    ) -> (Vec<Vec<u64>>, Vec<Vec<u8>>, Vec<Vec<u64>>) {
        let mut rng = rng_fn();

        // Create A (m x k) with random u64 values
        let mut a = vec![vec![0u64; k]; m];
        for row in a.iter_mut() {
            for val in row.iter_mut() {
                *val = rng.random_range(0..P);
            }
        }
        // Create B (K x N) with boolean values
        let mut b = vec![vec![0u8; n]; k];
        for row in b.iter_mut() {
            for val in row.iter_mut() {
                *val = rng.random_bool(0.5) as u8;
            }
        }
        // Create C (m x n) initialized to zero
        let c = vec![vec![0u64; n]; m];
        (a, b, c)
    }

    fn setup_matrices_2d_at_ct(
        m: usize,
        k: usize,
        n: usize
    ) -> (Vec<Vec<u64>>, Vec<Vec<u8>>, Vec<Vec<u64>>) {
        let mut rng = rng_fn();

        // Create AT (k x m) with random u64 values
        let mut a = vec![vec![0u64; m]; k];
        for row in a.iter_mut() {
            for val in row.iter_mut() {
                *val = rng.random_range(0..P);
            }
        }
        // Create B (K x N) with boolean values
        let mut b = vec![vec![0u8; n]; k];
        for row in b.iter_mut() {
            for val in row.iter_mut() {
                *val = rng.random_bool(0.5) as u8;
            }
        }
        // Create CT (n x m) initialized to zero
        let c = vec![vec![0u64; m]; n];
        (a, b, c)
    }

    // 按模 p 比较两个矩阵（按 row-major 一维向量存储），
    // rows x cols 指明矩阵维度。返回 true 当且仅当对于所有 (r,c):
    // a[r,c] % p == b[r,c] % p。
    fn matrices_equal_mod(a: &[u64], b: &[u64], rows: usize, cols: usize, p: u64) -> bool {
        if a.len() != b.len() {
            return false;
        }
        if a.len() != rows.checked_mul(cols).unwrap_or(usize::MAX) {
            // 长度不匹配给出 false
            return false;
        }
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if a[idx] % p != b[idx] % p {
                    return false;
                }
            }
        }
        true
    }

    /// 诊断版本：若不相等返回 Some((r, c, a_mod, b_mod))，否则返回 None。
    // fn matrices_equal_mod_report(
    //     a: &[u64],
    //     b: &[u64],
    //     rows: usize,
    //     cols: usize,
    //     p: u64
    // ) -> Option<(usize, usize, u64, u64)> {
    //     if a.len() != b.len() {
    //         return Some((usize::MAX, usize::MAX, a.len() as u64, b.len() as u64));
    //     }
    //     if a.len() != rows.checked_mul(cols).unwrap_or(usize::MAX) {
    //         return Some((usize::MAX, usize::MAX, a.len() as u64, rows as u64));
    //     }
    //     for r in 0..rows {
    //         for c in 0..cols {
    //             let idx = r * cols + c;
    //             let am = a[idx] % p;
    //             let bm = b[idx] % p;
    //             if am != bm {
    //                 return Some((r, c, am, bm));
    //             }
    //         }
    //     }
    //     None
    // }

    /// Transpose CT (N x M) -> returns C (M x N).
    ///
    /// - `CT` is a slice representing an N x M matrix in row-major order (rows = N, cols = M).
    /// - Returns a Vec<u64> of length M * N containing the transposed matrix (M x N) in row-major.
    ///
    /// Example:
    ///   let C = transpose_matrix(&CT_slice, Nv, Mv);
    pub fn transpose_matrix(CT: &[u64], Nv: usize, Mv: usize) -> Vec<u64> {
        assert_eq!(
            CT.len(),
            Nv.checked_mul(Mv).expect("size overflow"),
            "CT length mismatch Nv*Mv"
        );
        let mut C = vec![0u64; Mv.checked_mul(Nv).expect("size overflow")];

        // For each (r, c) in CT (r: 0..Nv, c: 0..Mv), set C[c, r] = CT[r, c].
        for r in 0..Nv {
            let base_r = r * Mv;
            for c in 0..Mv {
                // target row = c, target col = r, number of columns in target = Nv
                C[idx(c, r, Nv)] = CT[base_r + c];
            }
        }
        C
    }

    #[test]
    fn test_reductions() {
        assert_eq!(P, 0x1ffffffffc000001);

        // Test v2 (lazy)
        // P + 1
        assert_eq!(reduce_lazy(P + 1) % P, 1);
        // P - 1
        assert_eq!(reduce_lazy(P - 1) % P, P - 1);
        // 2P
        let res_2p = reduce_lazy(2 * P);
        assert_eq!(reduce(res_2p), P);
    }

    #[test]
    fn test_matmul_correctness() {
        let (A, AT, B) = setup_matrices(K_TEST, N_TEST);
        let mut C_naive = vec![0u64; M_TEST * N_TEST];
        let mut C_naive_t = vec![0u64; M_TEST * N_TEST];
        let mut C_v1 = vec![0u64; M_TEST * N_TEST];
        let mut C_v2 = vec![0u64; M_TEST * N_TEST];
        let mut CT = AlignedVec::<u64>::new(N_TEST * M_TEST); // N x 8

        matmul_naive(&A, &B, &mut C_naive, K_TEST, N_TEST);
        matmul_naive_t(&AT, &B, &mut C_naive_t, K_TEST, N_TEST);
        assert!(
            matrices_equal_mod(&C_naive, &C_naive_t, M_TEST, N_TEST, P),
            "Naive T version failed (not equal mod P)"
        );
        matmul_v1_scalar(&A, &B, &mut C_v1, K_TEST, N_TEST);
        assert!(
            matrices_equal_mod(&C_naive, &C_v1, M_TEST, N_TEST, P),
            "V1 Scalar version failed (not equal mod P)"
        );
        matmul_v2_scalar(&AT, &B, &mut C_v2, K_TEST, N_TEST);
        assert!(
            matrices_equal_mod(&C_naive, &C_v2, M_TEST, N_TEST, P),
            "V2 Scalar version failed (not equal mod P)"
        );
        if !field::avx512::has_avx512f() {
            println!("Skipping AVX-512 correctness test: not supported.");
            return;
        }
        unsafe {
            matmul::avx512::matmul_v2_avx512(&AT, &B, &mut CT, K_TEST, N_TEST);
        }
        let C_avx512 = transpose_matrix(&CT, N_TEST, M_TEST);
        assert!(
            matrices_equal_mod(&C_naive, &C_avx512, M_TEST, N_TEST, P),
            "V2 AVX-512 version failed (not equal mod P)"
        );
    }

    #[test]
    fn test_matmul_performance() {
        println!("--- Performance Test (M={}, K={}, N={}) ---", M_BENCH, K_BENCH, N_BENCH);
        let (A, AT, B) = setup_matrices(K_BENCH, N_BENCH);
        let mut C_out = vec![0u64; M_BENCH * N_BENCH];
        let mut CT = AlignedVec::<u64>::new(N_BENCH * CONST_M); // N x 8
        let (_A_2d, _B_2d, C_2d) = setup_matrices_2d(M_BENCH, K_BENCH, N_BENCH);
        let (AT_2d, B_2d_at_ct, CT_2d) = setup_matrices_2d_at_ct(M_BENCH, K_BENCH, N_BENCH);
        let mut _C_out_2d = C_2d;
        let mut _CT_2d = CT_2d;
        // (K x N)
        let _B_2d_bool = vec![vec![0u8; N_BENCH]; K_BENCH];

        // Naive (u128)
        let start = Instant::now();
        matmul_naive(&A, &B, &mut C_out, K_BENCH, N_BENCH);
        println!("Naive (u128):    \t {:.2?}", start.elapsed());

        // V1 Scalar (Bad Cache)
        let start = Instant::now();
        matmul_v1_scalar(&A, &B, &mut C_out, K_BENCH, N_BENCH);
        println!("V1 Scalar (Bad A): \t {:.2?}", start.elapsed());

        // V2 Scalar (Good Cache)
        let start = Instant::now();
        matmul_v2_scalar(&AT, &B, &mut C_out, K_BENCH, N_BENCH);
        println!("V2 Scalar (Good AT): \t {:.2?}", start.elapsed());

        // v5 Scalar (Good Cache)
        let start = Instant::now();
        let _C = matmul_v5_scalar(&AT_2d, &B_2d_at_ct);
        println!("V5 Scalar 2D: \t {:.2?}", start.elapsed());

        // V2 AVX-512
        if !field::avx512::has_avx512f() {
            println!("V2 AVX-512:      \t SKIPPED (not supported)");
            return;
        }
        let start = Instant::now();
        unsafe {
            matmul::avx512::matmul_v2_avx512(&AT, &B, &mut CT, K_BENCH, N_BENCH);
        }
        println!("V2 AVX-512:      \t {:.2?}", start.elapsed());

        // V3 AVX-512
        let start = Instant::now();
        unsafe {
            matmul::avx512::matmul_v3_avx512(&AT, &B, &mut CT, K_BENCH, N_BENCH);
        }
        println!("V3 AVX-512:      \t {:.2?}", start.elapsed());

        // V4 AVX-512
        let start = Instant::now();
        unsafe {
            matmul::avx512::matmul_v4_avx512(&AT, &B, &mut CT, K_BENCH, N_BENCH);
        }
        println!("V4 AVX-512:      \t {:.2?}", start.elapsed());
    }

    /// # Benchmark for field_mat_mul_bool_mat
    /// Platform: AMD Zen 5 (Google Cloud C4D, 4 vCPUs (4 physical cores), 32 GB, AMD Turin)
    /// field_mat_mul_bool_mat           9.01s
    /// Result matrix size: 8 x 32768
    #[test]
    fn bench_field_mat_mul_bool_mat_large() {
        let mut rng = rng_fn();
        // dims
        let n: usize = 8;
        let m: usize = 1 << 15; // 32768
        let p: usize = 1 << 15; // 32768

        println!("Preparing A ({} x {}) and B ({} x {}) ...", n, m, m, p);

        // Build A: n x m with small integer values (convertible to field elements)
        let a: Vec<Vec<FGoldilocks>> = (0..n)
            .map(|i| {
                (0..m)
                    .map(|j| {
                        // use small integers to ensure conversion is valid
                        FGoldilocks::from((i * m + j) as u64)
                    })
                    .collect()
            })
            .collect();

        // Build B: m x p boolean matrix.
        // Sparse deterministic pattern: 50% true and 50% false.
        // This keeps memory and construction cost bounded while still exercising the main loops.
        let mut b: Vec<Vec<bool>> = Vec::with_capacity(m);
        for _i in 0..m {
            let mut row: Vec<bool> = Vec::with_capacity(p);
            for _j in 0..p {
                // Deterministic pattern: true if (i + j) is even, false if odd
                row.push(rng.random_bool(0.5));
            }
            b.push(row);
        }

        let start = Instant::now();
        let res = field_mat_mul_bool_mat::<FGoldilocks>(&a, &b);
        println!("field_mat_mul_bool_mat    \t {:.2?}", start.elapsed());
        println!("Result matrix size: {} x {}", res.len(), res[0].len());
    }

    /// # Benchmark for bookkeeping_sis_hash
    /// Copied from https://github.com/guo-yanpei/sis_hash.git
    /// RUSTFLAGS="-C target-cpu=native" cargo test tests::bench_bookkeeping_sis_hash --release -- --nocapture
    /// Platform: AMD Zen 5 (Google Cloud C4D, 4 vCPUs (4 physical cores), 32 GB, AMD Turin)
    /// Encoding: 410.38ms
    /// MatMul: 642.29ms
    /// Shape of A: 8 times 32768
    /// Shape of F: 512 times 16384
    /// Shape of B: 32768 times 32768
    /// Shape of C: 8 times 32768
    /// test tests::bench_bookkeeping_sis_hash ... ok
    #[test]
    fn bench_bookkeeping_sis_hash() {
        let mut rng = test_rng();
        let log_n = 9;
        let log_m = 14;
        let f_coeff = (0..1 << log_n)
            .map(|_| {
                (0..1 << log_m)
                    .map(|_| <FGoldilocks as UniformRand>::rand(&mut rng))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let domain = Radix2EvaluationDomain::<FGoldilocks>::new(1 << (log_m + 1)).unwrap();

        let start = Instant::now();
        let f_codeword = f_coeff
            .iter()
            .map(|x| domain.fft(x))
            .collect::<Vec<Vec<FGoldilocks>>>();
        println!("Encoding: {:.2?}", start.elapsed());

        let a = (0..(1 << log_n) * 8 * 256)
            .map(|_| {
                [0; 8].map(|_| {
                    PrimeField::into_bigint(<FGoldilocks as UniformRand>::rand(&mut rng)).0
                        [0] as u128
                })
            })
            .collect::<Vec<_>>();

        let mut hashes = vec![[0u128; 8]; 1 << (log_m + 1)];
        let start = Instant::now();
        for i in 0..1 << log_n {
            for j in 0..1 << (log_m + 1) {
                let mut cnt = i * 8 * 256;
                let x = PrimeField::into_bigint(f_codeword[i][j]).to_bytes_le();
                assert_eq!(x.len(), 8);
                for k in x {
                    let idx = cnt + (k as usize);
                    hashes[j][0] += a[idx][0];
                    hashes[j][1] += a[idx][1];
                    hashes[j][2] += a[idx][2];
                    hashes[j][3] += a[idx][3];
                    hashes[j][4] += a[idx][4];
                    hashes[j][5] += a[idx][5];
                    hashes[j][6] += a[idx][6];
                    hashes[j][7] += a[idx][7];
                    cnt += 256;
                }
            }
        }
        for i in hashes.iter_mut() {
            for j in i.iter_mut() {
                *j %= 18446744069414584321;
            }
        }
        println!("MatMul: {:.2?}", start.elapsed());
        println!("Shape of A: {} times {}", a[0].len(), (a.len() / 256) * 8);
        println!("Shape of F: {} times {}", f_coeff.len(), f_coeff[0].len());
        println!("Shape of B: {} times {}", f_codeword.len() * 64, f_codeword[0].len());
        println!("Shape of C: {} times {}", 8, hashes.len());
    }

    /// # Benchmark for bookkeeping_sis_hash using 2^61-2^26+1
    /// RUSTFLAGS="-C target-cpu=native" cargo test tests::bench_bookkeeping_sis_hash_opt --release -- --nocapture
    /// Platform: AMD Zen 5 (Google Cloud C4D, 4 vCPUs (4 physical cores), 32 GB, AMD Turin)
    /// MatMul: 357.31ms
    /// Shape of A: 8 times 32768
    /// Shape of B: 32768 times 32768
    /// Shape of C: 8 times 32768
    #[test]
    fn bench_bookkeeping_sis_hash_opt() {
        // shake of hashes: K_BENCH x 8
        let mut hashes = vec![[0u64; CONST_M]; K_BENCH];
        // >>6: u64 = 64 bits
        // shape of f_codeword: (K_BENCH >> 6) times N_BENCH
        let mut f_codeword = vec![[0u64; N_BENCH]; K_BENCH >> 6];
        // shape of a: (N_BENCH * 32) times 8
        let a = (0..N_BENCH * 32)
            .map(|_| { [0; 8].map(|_| { rng_fn().random_range(0..P) as u64 }) })
            .collect::<Vec<_>>();

        for i in 0..K_BENCH >> 6 {
            for j in 0..N_BENCH {
                f_codeword[i][j] = rng_fn().random_range(0..P);
            }
        }

        let start = Instant::now();
        for i in 0..K_BENCH >> 6 {
            for j in 0..N_BENCH {
                let mut cnt = i * 8 * 256;
                let x = f_codeword[i][j].to_le_bytes();
                assert_eq!(x.len(), 8);
                for k in x {
                    let idx = cnt + (k as usize);
                    hashes[j][0] += a[idx][0];
                    hashes[j][1] += a[idx][1];
                    hashes[j][2] += a[idx][2];
                    hashes[j][3] += a[idx][3];
                    hashes[j][4] += a[idx][4];
                    hashes[j][5] += a[idx][5];
                    hashes[j][6] += a[idx][6];
                    hashes[j][7] += a[idx][7];
                    cnt += 256;
                }
                hashes[j][0] = reduce(hashes[j][0]);
                hashes[j][1] = reduce(hashes[j][1]);
                hashes[j][2] = reduce(hashes[j][2]);
                hashes[j][3] = reduce(hashes[j][3]);
                hashes[j][4] = reduce(hashes[j][4]);
                hashes[j][5] = reduce(hashes[j][5]);
                hashes[j][6] = reduce(hashes[j][6]);
                hashes[j][7] = reduce(hashes[j][7]);
            }
        }

        println!("MatMul: {:.2?}", start.elapsed());
        println!("Shape of A: {} times {}", a[0].len(), (a.len() / 256) * 8);
        println!("Shape of B: {} times {}", f_codeword.len() * 64, f_codeword[0].len());
        println!("Shape of C: {} times {}", 8, hashes.len());
    }
}
