// src/poly/gdn_head_map.hpp - which key head a value head of the gated delta net reads, an architecture's own
// choice, and the step launches that take it.
//
// llama.cpp's graphs pair the heads two different ways, and the pairing decides which key a value head's error is
// measured against: nothing else changes, so a wrong map is a wrong answer rather than an error.
//   modulo     every graph of the other architectures (qwen35moe.cpp's ggml_repeat_4d over the key heads): a value
//              head h reads key head h % key_heads.  This is what gdn_step() has always done and what the core's
//              tensor-core prefill contract names (include/strata/kernels/gdn_mma.hpp).
//   interleave qwen3next.cpp's graph, which reshapes to [..., key_heads, 1], repeats the new axis by
//              heads / key_heads and reshapes back, leaving each key head beside its own value heads: a value
//              head h reads key head h / (heads / key_heads).
//
// The map is a compile-time choice here (a template parameter of the kernels in kernels.cu), so the modulo path
// compiles to exactly the code it compiles to without this file, bit for bit.  CUDA and HIP build the mapped
// launches; the other backends build none and run no architecture whose map is not the modulo (engine.cpp's
// factory says so).  A poly-local header, like qwen4_kernels.hpp: the core kernels.hpp is the Strata project's.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

struct SeqStates;   // strata/poly/kernels.hpp defines it; this header only names it in a reference

enum class GdnHeadMap { modulo, interleave };

// The function is called in the kernels (device code) and in host code alike, and this file is compiled by the
// host compiler too (qwen3next.cpp and its test), where __host__ __device__ does not exist.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_GDN_MAP_HD __host__ __device__
#else
#define STRATA_GDN_MAP_HD
#endif

/// The key head value head h reads.  heads % key_heads == 0 (Qwen35::load_geometry() requires it).
constexpr STRATA_GDN_MAP_HD int gdn_key_head(int h, int heads, int key_heads, GdnHeadMap map) {
    return map == GdnHeadMap::modulo ? h % key_heads : h / (heads / key_heads);
}

/// gdn_step() and gdn_step_seqs() (their signatures in strata/poly/kernels.hpp) with the pairing the architecture's
/// graph uses.  CUDA and HIP define these from the same kernels that serve the plain calls, instantiated at the
/// map given.  Every other argument and the result's bits are the plain call's.
void gdn_step_mapped(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s,
                     const float* z, const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows,
                     float norm_eps, void* stream, void* snap, size_t stride, unsigned snaps, int snap_fmt,
                     uint32_t* snap_ovf, GdnHeadMap map);
void gdn_step_seqs_mapped(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                          const SeqStates& seqs, const float* z, const float* o_norm, float* out, int dim,
                          int n_head, int k_heads, int rows, float norm_eps, void* stream, GdnHeadMap map);

}  // namespace strata::poly
