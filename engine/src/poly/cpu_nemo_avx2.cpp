// src/poly/cpu_nemo_avx2.cpp - AVX2+FMA+F16C 4-row x4 & exact zero-skipping sparse down kernels.
// Compiled with -mavx2 -mfma -mf16c (GCC/Clang) or /arch:AVX2 (MSVC). Zero static constructors.
#include "cpu_nemo_avx2.hpp"

#define STRATA_POLY_NEMO_VNNI 0
#define STRATA_POLY_NEMO_X4_FN cpu_nemo_dot_x4_avx2
#define STRATA_POLY_NEMO_1S_FN cpu_nemo_dot_1_sparse_avx2
#define STRATA_POLY_NEMO_IQ1S_ROWS_FN cpu_nemo_dot_iq1_s_rows_avx2
#include "cpu_nemo_avx2.inc"
