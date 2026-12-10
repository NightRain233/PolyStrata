// metal/src/poly/qsa_mpp.cpp - Host launcher for Apple10 Metal 4 MPP COOP_K4 batch QSA attention.
#include "qsa_mpp.hpp"
#include "moe_mpp.hpp"
#include "launch.hpp"

#include <string>

namespace strata::poly::metal_detail {
namespace {

struct QsaMppArgs {
    const void* p[10]{};
    uint64_t k_cs = 0;
    uint64_t v_cs = 0;
    int sel_cap = 0, n_head = 0, n_kv = 0, ring = 0;
    float scale = 0.0f;
    int pad = 0;
};
static_assert(sizeof(QsaMppArgs) == 120);

const std::string& qsa_mpp_source() {
    static const std::string src = read_source(STRATA_POLY_QSA_MPP_SOURCE);
    return src;
}

bool qsa_mpp_ready() {
    static const bool ok = [] {
        std::string err;
        return gpu::metal::pipeline("poly_qsa_mpp", qsa_mpp_source().c_str(), "q4_qsa_attend_batch_mpp_q8", err) != nullptr &&
               gpu::metal::pipeline("poly_qsa_mpp", qsa_mpp_source().c_str(), "q4_qsa_attend_batch_mpp_f16", err) != nullptr;
    }();
    return ok;
}

}  // namespace

bool qsa_mpp_attend_batch(const float* q, const uint16_t* keys, const uint16_t* vals,
                          Kvq8 kq8, Kvq8 vq8, const int32_t* sel_ids, int sel_cap,
                          const int32_t* sel_count, float* out, int dim, int n_head,
                          int n_kv, int rows, float scale, int ring, void* stream) {
    if (!qsa_mpp_enabled() || !gpu::metal::optimize() || !coop_k4() || !qsa_mpp_ready()) return false;
    if (rows <= 0 || dim != 256 || n_kv <= 0 || n_head % n_kv != 0) return false;
    const int G = n_head / n_kv;
    if (G < 1 || G > 16) return false;

    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const uint64_t k_cs = is_q8 ? (kq8.rs ? uint64_t(kq8.rs) : uint64_t(n_kv) * 256ULL) : 0ULL;
    const uint64_t v_cs = is_q8 ? (vq8.rs ? uint64_t(vq8.rs) : uint64_t(n_kv) * 256ULL) : 0ULL;
    if (is_q8 && ((k_cs % 32ULL) != 0ULL || (v_cs % 32ULL) != 0ULL)) return false;

    QsaMppArgs a{};
    a.p[0] = q;
    a.p[1] = is_q8 ? nullptr : keys;
    a.p[2] = is_q8 ? nullptr : vals;
    a.p[3] = is_q8 ? kq8.codes : nullptr;
    a.p[4] = is_q8 ? kq8.scales : nullptr;
    a.p[5] = is_q8 ? vq8.codes : nullptr;
    a.p[6] = is_q8 ? vq8.scales : nullptr;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.p[9] = out;
    a.k_cs = k_cs;
    a.v_cs = v_cs;
    a.sel_cap = sel_cap;
    a.n_head = n_head;
    a.n_kv = n_kv;
    a.ring = ring;
    a.scale = scale;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const gpu::metal::Access modes[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
    };
    const size_t sizes[10] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b, q_b};
    const char* kname = is_q8 ? "q4_qsa_attend_batch_mpp_q8" : "q4_qsa_attend_batch_mpp_f16";
    dispatch("poly_qsa_mpp", qsa_mpp_source(), kname, a, stream,
             {uint32_t(n_kv), uint32_t(rows), 1u}, 128u, {a.p, 10, true, nullptr, modes, sizes});
    return true;
}

}  // namespace strata::poly::metal_detail
