# SIS MatMul

## MatMul Demos

running 4 tests
Preparing A (8 x 32768) and B (32768 x 32768) ...
--- Performance Test (M=8, K=32768, N=32768) ---
test tests::test_reductions ... ok
test tests::test_matmul_correctness ... ok
field_mat_mul_bool_mat           8.96s
Result matrix size: 8 x 32768
test tests::bench_field_mat_mul_bool_mat_large ... ok
test tests::test_matmul_performance has been running for over 60 seconds
Naive (u128):            83.43s
V1 Scalar (Bad A):       6.61s
V2 Scalar (Good AT):     5.93s
V5 Scalar 2D:    6.48s
V2 AVX-512:              2.17s
V3 AVX-512:              2.08s
V4 AVX-512:              2.04s
test tests::test_matmul_performance ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 118.00s

## bookkeeping sis hash

### YanPei version

Copied from https://github.com/guo-yanpei/sis_hash.git

RUSTFLAGS="-C target-cpu=native" cargo test tests::bench_bookkeeping_sis_hash --release -- --nocapture

Encoding: 410.38ms
MatMul: 642.29ms
Shape of A: 8 times 32768
Shape of F: 512 times 16384
Shape of B: 32768 times 32768
Shape of C: 8 times 32768
test tests::bench_bookkeeping_sis_hash ... ok

### Small field version

RUSTFLAGS="-C target-cpu=native" cargo test tests::bench_bookkeeping_sis_hash_opt --release -- --nocapture

MatMul: 357.31ms
Shape of A: 8 times 32768
Shape of B: 32768 times 32768
Shape of C: 8 times 32768
