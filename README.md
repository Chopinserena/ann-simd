# ANN SIMD Optimization

This repository contains the SIMD implementation for the ANN topic in the
parallel programming course assignment.

## What Was Changed

The original framework calls `flat_search(...)` from `flat_scan.h`. Because the
course framework marks `flat_scan.h` as read-only, the optimized implementation
is added in `main.cc` as `flat_search_simd(...)`, and the query loop calls that
function instead.

The SIMD inner-product kernel supports:

- ARM NEON on the OpenEuler aarch64 server.
- AVX2/FMA on x86 machines.
- Scalar fallback when neither SIMD backend is available.

## Server Build Command

The official server guide uses:

```bash
g++ main.cc -o main -O2 -fopenmp -lpthread -std=c++11
```

## Server Test Command

Run the official test script from the `ann` directory:

```bash
bash test.sh 1 1
```

The latest server run produced:

```text
average recall: 0.99995
average latency (us): 5375.34
```

The full captured output is in `results/server_ann_transcript.txt`.

## Notes

`test.sh` and `qsub.sh` are course-provided executable scripts and are not
included in this public repository.
