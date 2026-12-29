// src/poly/npu_xdna_linear.cpp - Runtime-loaded AMD XDNA 2 (AIE2P) BFP16 Dense Linear Offload Engine.
#if defined(STRATA_POLY_HIP_F16_WMMA) && defined(__linux__)

#include "npu_xdna_linear.hpp"
#include "npu_xdna_abi.h"
#include "poly_env.hpp"

#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::poly {

bool hip_npu_enabled() {
    static const bool on = [] {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_HIP_NPU");
        return v != nullptr && std::strcmp(v, "0") != 0;
    }();
    return on;
}

int hip_npu_mask() {
    static const int mask = [] {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_HIP_NPU_MASK");
        if (!v) return 3;  // default: GDN Z (1) + QSA Gate (2); Shared Expert (4) opt-in via mask=7
        const int m = std::atoi(v);
        return (m >= 0 && m <= 7) ? m : 3;
    }();
    return mask;
}

namespace {

bool hip_npu_force_sync() {
    static const bool s =
        strata::poly::env::env_flag_default("STRATA_POLY_HIP_NPU_SYNC", false, strata::poly::env::BoolParse::OneFirst);
    return s;
}

constexpr size_t kQ8BlockBytes = 34u;
constexpr size_t kABytes = (size_t) XdnaLinearEngine::kMPad * (size_t) XdnaLinearEngine::kKChunk * 9u / 8u;
constexpr size_t kCZBytes = (size_t) XdnaLinearEngine::kMPad * 4096u * 2u;
constexpr size_t kCShGuBytes = (size_t) XdnaLinearEngine::kMPad * 1024u * 2u;
constexpr size_t kCShDnBytes = (size_t) XdnaLinearEngine::kMPad * 2048u * 2u;

inline bool file_exists(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0;
}

inline std::string exe_dir() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return ".";
    buf[n] = '\0';
    std::string s(buf);
    const size_t slash = s.find_last_of('/');
    return (slash == std::string::npos) ? "." : s.substr(0, slash);
}

inline float fp16_to_f32_cpu(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal
            float v = (float) mant * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline float bf16_to_f32_cpu(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void encode_bfp8_cpu(const float v[8], uint8_t out9[9]) {
    uint32_t max_exp = 0;
    for (int i = 0; i < 8; ++i) {
        uint32_t b;
        std::memcpy(&b, &v[i], 4);
        const uint32_t e = (b >> 23) & 0xFFu;
        if (e > max_exp) max_exp = e;
    }
    if (max_exp == 0u || max_exp >= 254u) {
        out9[0] = static_cast<uint8_t>(max_exp >= 254u ? 254u : 0u);
        std::memset(out9 + 1, 0, 8);
        return;
    }
    const int inv_exp = 260 - static_cast<int>(max_exp);
    float inv_scale;
    if (inv_exp >= 1 && inv_exp <= 254) {
        const uint32_t bits = static_cast<uint32_t>(inv_exp) << 23;
        std::memcpy(&inv_scale, &bits, 4);
    } else {
        inv_scale = std::ldexp(1.0f, 133 - static_cast<int>(max_exp));
    }
    int q[8];
    bool carry = false;
    for (int i = 0; i < 8; ++i) {
        q[i] = static_cast<int>(std::nearbyintf(v[i] * inv_scale));
        if (q[i] > 127) carry = true;
    }
    if (carry) {
        ++max_exp;
        inv_scale *= 0.5f;
        for (int i = 0; i < 8; ++i) {
            q[i] = std::clamp(static_cast<int>(std::nearbyintf(v[i] * inv_scale)), -128, 127);
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            if (q[i] < -128) q[i] = -128;
        }
    }
    out9[0] = static_cast<uint8_t>(max_exp);
    for (int i = 0; i < 8; ++i) out9[1 + i] = static_cast<uint8_t>(static_cast<int8_t>(q[i]));
}

// Parallel CPU helper: runs fn(tid, n_threads) across up to max_threads threads.
template <typename Fn>
void run_parallel_cpu(int n_threads, Fn&& fn) {
    if (n_threads <= 1) {
        fn(0, 1);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve((size_t) (n_threads - 1));
    for (int t = 1; t < n_threads; ++t) {
        ts.emplace_back([&, t]() { fn(t, n_threads); });
    }
    fn(0, n_threads);
    for (auto& th : ts) th.join();
}

// Encode Q8_0 rows (accessed via row_src(n_out_idx) returning pointer to Q8_0 row of length k_valid)
// into universal K=2048 breuse 16-col paired bfp16ebs8 B layout [j:8][q:nc][kt:16][xp:4][subX:16][subN2:2][row8:8][9B].
template <typename RowPtrFn>
void pack_q8_rows_to_bfp_b(int n_out, int k_valid, uint8_t* dst_bfp, RowPtrFn&& row_ptr_fn) {
    const int nc = n_out / 512;
    const int total_stripes = 8 * nc;  // each stripe = 64 output cols x 2048 K = 147,456 B
    const size_t stripe_blocks = 16u * 4u * 16u * 2u;  // 2048 8x8 blocks per 64-col stripe
    const int n_threads = std::min(total_stripes, std::max(1, (int) std::thread::hardware_concurrency() / 2));

    run_parallel_cpu(n_threads, [&](int tid, int nt) {
        for (int s = tid; s < total_stripes; s += nt) {
            const int j = s / nc;
            const int q = s % nc;
            size_t blk_idx = (size_t) s * stripe_blocks;
            for (int kt = 0; kt < 16; ++kt) {
                for (int xp = 0; xp < 4; ++xp) {
                    for (int subX = 0; subX < 16; ++subX) {
                        for (int subN2 = 0; subN2 < 2; ++subN2) {
                            uint8_t* out = dst_bfp + blk_idx * 72u;
                            const int col = kt * 128 + subX * 8;
                            if (col >= k_valid) {
                                std::memset(out, 0, 72u);
                            } else {
                                const int qb = col >> 5;
                                const int qin = col & 31;
                                for (int row8 = 0; row8 < 8; ++row8) {
                                    const int n_row = ((j * nc + q) * 4 + xp) * 16 + subN2 * 8 + row8;
                                    const uint8_t* row_base = row_ptr_fn(n_row);
                                    const uint8_t* bp = row_base + (size_t) qb * kQ8BlockBytes;
                                    uint16_t dh;
                                    std::memcpy(&dh, bp, 2);
                                    const float d = fp16_to_f32_cpu(dh);
                                    const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                                    float v[8];
                                    for (int t = 0; t < 8; ++t) v[t] = d * static_cast<float>(qs[qin + t]);
                                    encode_bfp8_cpu(v, out + row8 * 9);
                                }
                            }
                            ++blk_idx;
                        }
                    }
                }
            }
        }
    });
}

// Persistent low-overhead barrier thread pool for fast CPU SwiGLU + bfp16 pack of sh_down input (kt=0..3).
class CpuPackPool {
public:
    explicit CpuPackPool(int n_workers = 8) : n_workers_(std::max(1, n_workers)) {
        threads_.reserve((size_t) (n_workers_ - 1));
        for (int t = 1; t < n_workers_; ++t) {
            threads_.emplace_back([this, t]() { worker_loop(t); });
        }
    }
    ~CpuPackPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& th : threads_) th.join();
    }

    // Read tiled BF16 bo_c_shgu [2048, 1024] (cols 0..511=gate, 512..1023=up), apply silu(g)*u (+ optional clamp),
    // and write kt=0..3 (K=0..511) directly into bo_a_shdn [M=2048, K=2048] breuse bfp16ebs8 layout!
    // (kt=4..15 in bo_a_shdn remain permanently zeroed.)
    void run_swiglu_pack_shdn(const uint16_t* c_shgu, uint8_t* a_shdn, int m_real, float clamp_limit) {
        c_shgu_ = c_shgu;
        a_shdn_ = a_shdn;
        m_real_ = m_real;
        clamp_ = clamp_limit;
        if (n_workers_ == 1) {
            do_slice(0);
            return;
        }
        done_count_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++gen_;
        }
        cv_.notify_all();
        do_slice(0);
        // Spin-wait briefly for sibling threads (~80 us task!)
        while (done_count_.load(std::memory_order_acquire) < n_workers_ - 1) {
            std::this_thread::yield();
        }
    }

private:
    static inline size_t c_tiled_off(int row, int col) {
        return ((((size_t) (col >> 6) * 32u + (size_t) (row >> 6)) << 12) +
                ((size_t) (((row >> 3) & 7) * 8 + ((col >> 3) & 7)) << 6) +
                (size_t) ((row & 7) * 8 + (col & 7)));
    }

    void do_slice(int tid) {
        // Total 64-row strips = 32 (r in 0..7, i in 0..3). Split 32 strips across n_workers_!
        const int m_real = m_real_;
        const float clamp_v = clamp_;
        const uint16_t* c_shgu = c_shgu_;
        uint8_t* a_shdn = a_shdn_;

        for (int ri = tid; ri < 32; ri += n_workers_) {
            const int row_base = ri * 64;
            // Inside strip ri, there are 16 kt chunks (each 128 blocks = 9216 B); we only write kt = 0..3!
            // Each kt has 4 yp * 16 subX * 2 subY2 = 128 8x8 blocks (9216 B).
            // Offset of strip ri in a_shdn: ri * 16 * 128 * 72 = ri * 147456 bytes.
            uint8_t* strip_dst = a_shdn + (size_t) ri * 147456u;
            for (int kt = 0; kt < 4; ++kt) {
                uint8_t* kt_dst = strip_dst + (size_t) kt * 9216u;
                size_t blk_idx = 0;
                for (int yp = 0; yp < 4; ++yp) {
                    for (int subX = 0; subX < 16; ++subX) {
                        const int col = kt * 128 + subX * 8;  // 0..504 (exact 8-aligned!)
                        for (int subY2 = 0; subY2 < 2; ++subY2) {
                            uint8_t* out = kt_dst + blk_idx * 72u;
                            const int r0 = row_base + yp * 16 + subY2 * 8;
                            if (r0 >= m_real) {
                                std::memset(out, 0, 72u);
                            } else {
                                // Fast direct offsets inside the 64x64 C tiles for gate (col) and up (col+512)!
                                const size_t g_blk_off = c_tiled_off(r0, col);
                                const size_t u_blk_off = c_tiled_off(r0, col + 512);
                                for (int row8 = 0; row8 < 8; ++row8) {
                                    if (r0 + row8 >= m_real) {
                                        std::memset(out + row8 * 9, 0, 9u);
                                        continue;
                                    }
                                    const uint16_t* gp = c_shgu + g_blk_off + (size_t) row8 * 8u;
                                    const uint16_t* up = c_shgu + u_blk_off + (size_t) row8 * 8u;
                                    float v[8];
                                    for (int t = 0; t < 8; ++t) {
                                        const float g = bf16_to_f32_cpu(gp[t]);
                                        const float u = bf16_to_f32_cpu(up[t]);
                                        float val = (g / (1.0f + std::exp(-g))) * u;
                                        if (clamp_v > 0.0f) val = std::clamp(val, -clamp_v, clamp_v);
                                        v[t] = val;
                                    }
                                    encode_bfp8_cpu(v, out + row8 * 9);
                                }
                            }
                            ++blk_idx;
                        }
                    }
                }
            }
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            lk.unlock();
            do_slice(tid);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_workers_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::atomic<int> done_count_{0};
    const uint16_t* c_shgu_ = nullptr;
    uint8_t* a_shdn_ = nullptr;
    int m_real_ = 0;
    float clamp_ = 0.0f;
};

struct SharedUserBo {
    void* host = nullptr;
    void* gpu = nullptr;
    size_t bytes = 0;
    StrataXdnaBo bo = nullptr;
    bool hip_mapped = false;

    bool alloc(const StrataXdnaApi* api, StrataXdnaDev dev, size_t nbytes, int arg_idx, bool map_gpu) {
        bytes = (nbytes + 4095u) & ~size_t(4095u);
        host = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (host == MAP_FAILED) {
            host = nullptr;
            return false;
        }
        std::memset(host, 0, bytes);
        bo = api->alloc_userptr_bo(dev, host, bytes, arg_idx);
        if (!bo) {
            ::munmap(host, bytes);
            host = nullptr;
            return false;
        }
        if (map_gpu) {
            // Flush & invalidate CPU cache lines dirtied by memset() once at init; GPU reads/writes via
            // hipHostRegisterMapped bypass CPU cache and go directly to DRAM (verified bit-exact on Strix Halo).
            (void) api->sync_to_device(bo, bytes, 0);
            (void) api->sync_from_device(bo, bytes, 0);
            if (hipHostRegister(host, bytes, hipHostRegisterMapped) != hipSuccess ||
                hipHostGetDevicePointer(&gpu, host, 0) != hipSuccess) {
                (void) hipGetLastError();
                api->free_bo(bo);
                bo = nullptr;
                ::munmap(host, bytes);
                host = nullptr;
                return false;
            }
            hip_mapped = true;
        }
        return true;
    }

    // Strict reverse teardown order: XRT BO -> hipHostUnregister -> munmap!
    void release(const StrataXdnaApi* api) {
        if (bo && api) {
            api->free_bo(bo);
            bo = nullptr;
        }
        if (hip_mapped && host) {
            (void) hipHostUnregister(host);
            hip_mapped = false;
            gpu = nullptr;
        }
        if (host) {
            ::munmap(host, bytes);
            host = nullptr;
            bytes = 0;
        }
    }
};

enum class JobKind : int {
    kNone = 0,
    kGdnZ = 1,
    kQsaGate = 2,
    kShExp = 3,
};

struct EngineRegistry {
    std::mutex mu;
    std::unordered_map<const void*, XdnaLinearEngine*> map;
};

EngineRegistry& xdna_registry() {
    static EngineRegistry reg;
    return reg;
}

}  // namespace

struct XdnaLinearEngine::Impl {
    void* dl = nullptr;
    const StrataXdnaApi* api = nullptr;
    StrataXdnaDev dev = nullptr;
    int mask = 7;
    bool ok = false;

    // Reusable activation & output BOs
    SharedUserBo bo_a;         // [2048, 2048] bfp16ebs8 (GPU-mapped)
    SharedUserBo bo_a_shdn;    // [2048, 2048] bfp16ebs8 (CPU+NPU only, kt=4..15 permanently zero)
    SharedUserBo bo_c_z;       // [2048, 4096] bf16 (GPU-mapped, shared by GDN Z & QSA Gate)
    SharedUserBo bo_c_shgu;    // [2048, 1024] bf16 (CPU+NPU only)
    SharedUserBo bo_c_shdn[2]; // [2048, 2048] bf16 double-buffered (GPU-mapped)
    int shdn_buf_idx = 0;

    // Per-layer resident weight BOs (CPU+NPU only, zero GPU mapping needed)
    std::vector<SharedUserBo> w_gdn_z;
    std::vector<SharedUserBo> w_qsa_gate;
    std::vector<SharedUserBo> w_sh_gu;
    std::vector<SharedUserBo> w_sh_dn;
    size_t weight_bytes_total = 0;
    int n_gdn_reg = 0, n_qsa_reg = 0, n_sh_reg = 0;

    // HIP event signaling pack_a completion on GPU
    hipEvent_t ev_pack = nullptr;

    // Background NPU worker thread + low-power 2-thread CPU SwiGLU/pack pool
    // (fits comfortably in the ~2.5 ms MoE overlap slack without spiking APU CPU SPPT power).
    CpuPackPool cpu_pool{2};
    bool force_sync = false;
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv_req;
    std::condition_variable cv_done;
    bool stop = false;
    bool busy = false;
    bool last_ok = true;
    JobKind req_kind = JobKind::kNone;
    int req_il = -1;
    int req_rows = 0;
    float req_clamp = 0.0f;
    int req_shdn_slot = 0;

    void worker_main() {
        for (;;) {
            JobKind kind;
            int il, rows, shdn_slot;
            float clamp_v;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_req.wait(lk, [&]() { return stop || busy; });
                if (stop) return;
                kind = req_kind;
                il = req_il;
                rows = req_rows;
                clamp_v = req_clamp;
                shdn_slot = req_shdn_slot;
            }

            bool job_ok = true;
            // Wait for GPU pack_a_f16 kernel to finish writing bo_a
            if (hipEventSynchronize(ev_pack) != hipSuccess) {
                (void) hipGetLastError();
                job_ok = false;
            }
            if (job_ok) {
                if (kind == JobKind::kGdnZ) {
                    if ((force_sync && api->sync_to_device(bo_a.bo, kABytes, 0) != 0) ||
                        api->run_sync(dev, STRATA_XDNA_INST_N4096, bo_a.bo, w_gdn_z[(size_t) il].bo, bo_c_z.bo) != 0 ||
                        (force_sync && api->sync_from_device(bo_c_z.bo, kCZBytes, 0) != 0)) {
                        job_ok = false;
                    }
                } else if (kind == JobKind::kQsaGate) {
                    if ((force_sync && api->sync_to_device(bo_a.bo, kABytes, 0) != 0) ||
                        api->run_sync(dev, STRATA_XDNA_INST_N4096, bo_a.bo, w_qsa_gate[(size_t) il].bo, bo_c_z.bo) != 0 ||
                        (force_sync && api->sync_from_device(bo_c_z.bo, kCZBytes, 0) != 0)) {
                        job_ok = false;
                    }
                } else if (kind == JobKind::kShExp) {
                    if ((force_sync && api->sync_to_device(bo_a.bo, kABytes, 0) != 0) ||
                        api->run_sync(dev, STRATA_XDNA_INST_N1024, bo_a.bo, w_sh_gu[(size_t) il].bo, bo_c_shgu.bo) != 0 ||
                        api->sync_from_device(bo_c_shgu.bo, kCShGuBytes, 0) != 0) {
                        job_ok = false;
                    }
                    if (job_ok) {
                        cpu_pool.run_swiglu_pack_shdn(static_cast<const uint16_t*>(bo_c_shgu.host),
                                                      static_cast<uint8_t*>(bo_a_shdn.host), rows, clamp_v);
                        SharedUserBo& out_bo = bo_c_shdn[shdn_slot];
                        if (api->sync_to_device(bo_a_shdn.bo, kABytes, 0) != 0 ||
                            api->run_sync(dev, STRATA_XDNA_INST_N2048, bo_a_shdn.bo, w_sh_dn[(size_t) il].bo, out_bo.bo) != 0 ||
                            (force_sync && api->sync_from_device(out_bo.bo, kCShDnBytes, 0) != 0)) {
                            job_ok = false;
                        }
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu);
                last_ok = job_ok;
                busy = false;
                req_kind = JobKind::kNone;
            }
            cv_done.notify_all();
        }
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !busy; });
    }

    void teardown() {
        if (worker.joinable()) {
            wait_idle();
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_req.notify_all();
            worker.join();
        }
        if (ev_pack) {
            (void) hipEventDestroy(ev_pack);
            ev_pack = nullptr;
        }
        for (auto& b : w_gdn_z) b.release(api);
        for (auto& b : w_qsa_gate) b.release(api);
        for (auto& b : w_sh_gu) b.release(api);
        for (auto& b : w_sh_dn) b.release(api);
        w_gdn_z.clear();
        w_qsa_gate.clear();
        w_sh_gu.clear();
        w_sh_dn.clear();
        bo_a.release(api);
        bo_a_shdn.release(api);
        bo_c_z.release(api);
        bo_c_shgu.release(api);
        bo_c_shdn[0].release(api);
        bo_c_shdn[1].release(api);
        if (dev && api) {
            api->close(dev);
            dev = nullptr;
        }
        if (dl) {
            ::dlclose(dl);
            dl = nullptr;
        }
        api = nullptr;
        ok = false;
    }

    ~Impl() { teardown(); }
};

XdnaLinearEngine::XdnaLinearEngine() = default;
XdnaLinearEngine::~XdnaLinearEngine() { delete impl_; }

bool XdnaLinearEngine::active() const noexcept { return impl_ && impl_->ok; }

bool XdnaLinearEngine::init(int n_layers) {
    if (!hip_npu_enabled() || n_layers <= 0) return false;
    if (!file_exists("/dev/accel/accel0")) {
        std::fprintf(stderr, "strata-poly: xdna-npu: /dev/accel/accel0 not present; staying on GPU\n");
        return false;
    }

    auto p = std::make_unique<Impl>();
    p->mask = hip_npu_mask();
    p->force_sync = hip_npu_force_sync();
    if (p->mask == 0) return false;

    const std::string ed = exe_dir();
    const char* env_dir = strata::poly::env::env_nonempty_str("STRATA_POLY_HIP_NPU_DIR");
    std::vector<std::string> search_dirs;
    if (env_dir) search_dirs.emplace_back(env_dir);
    search_dirs.push_back(ed + "/npu_xdna");
    search_dirs.push_back(ed);

    // 1. Locate and dlopen libstrata_xdna_npu.so
    std::vector<std::string> lib_cands;
    if (env_dir) lib_cands.push_back(std::string(env_dir) + "/libstrata_xdna_npu.so");
    lib_cands.push_back(ed + "/libstrata_xdna_npu.so");
    lib_cands.emplace_back("libstrata_xdna_npu.so");

    for (const auto& cand : lib_cands) {
        p->dl = ::dlopen(cand.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (p->dl) break;
    }
    if (!p->dl) {
        std::fprintf(stderr, "strata-poly: xdna-npu: failed to load libstrata_xdna_npu.so (%s); staying on GPU\n",
                     ::dlerror());
        return false;
    }
    auto get_api = reinterpret_cast<strata_xdna_get_api_fn>(::dlsym(p->dl, "strata_xdna_get_api"));
    if (!get_api || !(p->api = get_api()) || p->api->abi_version != STRATA_XDNA_ABI_VERSION) {
        std::fprintf(stderr, "strata-poly: xdna-npu: incompatible plugin ABI; staying on GPU\n");
        return false;
    }

    // 2. Locate xclbin + instruction files
    std::string asset_dir;
    for (const auto& d : search_dirs) {
        if (file_exists(d + "/qwen4_k2048.xclbin") && file_exists(d + "/insts_n1024.bin") &&
            file_exists(d + "/insts_n2048.bin") && file_exists(d + "/insts_n4096.bin")) {
            asset_dir = d;
            break;
        }
    }
    if (asset_dir.empty()) {
        std::fprintf(stderr,
                     "strata-poly: xdna-npu: qwen4_k2048.xclbin + insts_n{1024,2048,4096}.bin not found "
                     "(set STRATA_POLY_HIP_NPU_DIR); staying on GPU\n");
        return false;
    }

    char err_buf[512] = {};
    p->dev = p->api->open((asset_dir + "/qwen4_k2048.xclbin").c_str(),
                          (asset_dir + "/insts_n1024.bin").c_str(),
                          (asset_dir + "/insts_n2048.bin").c_str(),
                          (asset_dir + "/insts_n4096.bin").c_str(),
                          err_buf, sizeof(err_buf));
    if (!p->dev) {
        std::fprintf(stderr, "strata-poly: xdna-npu: failed to open XDNA 2 device (%s); staying on GPU\n", err_buf);
        return false;
    }

    // 3. Allocate reusable shared userptr BOs (GPU-mapped only where GPU touches them)
    if (!p->bo_a.alloc(p->api, p->dev, kABytes, 3, true) ||
        !p->bo_a_shdn.alloc(p->api, p->dev, kABytes, 3, false) ||
        !p->bo_c_z.alloc(p->api, p->dev, kCZBytes, 5, true) ||
        !p->bo_c_shgu.alloc(p->api, p->dev, kCShGuBytes, 5, false) ||
        !p->bo_c_shdn[0].alloc(p->api, p->dev, kCShDnBytes, 5, true) ||
        !p->bo_c_shdn[1].alloc(p->api, p->dev, kCShDnBytes, 5, true)) {
        std::fprintf(stderr, "strata-poly: xdna-npu: failed to allocate shared userptr BOs; staying on GPU\n");
        return false;
    }
    if (hipEventCreateWithFlags(&p->ev_pack, hipEventDisableTiming) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }

    p->w_gdn_z.resize((size_t) n_layers);
    p->w_qsa_gate.resize((size_t) n_layers);
    p->w_sh_gu.resize((size_t) n_layers);
    p->w_sh_dn.resize((size_t) n_layers);
    p->ok = true;
    p->worker = std::thread([raw = p.get()]() { raw->worker_main(); });

    impl_ = p.release();
    return true;
}

bool XdnaLinearEngine::register_gdn_z(int il, const void* w_qkv_gate_dev, int n_qkv, int n_z, int k_in, void* stream) {
    if (!active() || !(impl_->mask & kMaskGdnZ)) return false;
    if (il < 0 || (size_t) il >= impl_->w_gdn_z.size() || !w_qkv_gate_dev) return false;
    if (n_z != 4096 || k_in != 2048) return false;

    const size_t row_b = (size_t) (k_in / 32) * kQ8BlockBytes;
    const size_t z_bytes = (size_t) n_z * row_b;
    std::vector<uint8_t> h_z(z_bytes);
    if (hipStreamSynchronize(static_cast<hipStream_t>(stream)) != hipSuccess ||
        hipMemcpy(h_z.data(), static_cast<const uint8_t*>(w_qkv_gate_dev) + (size_t) n_qkv * row_b, z_bytes,
                  hipMemcpyDeviceToHost) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }

    const size_t b_bfp_bytes = (size_t) n_z * (size_t) kKChunk * 9u / 8u;
    SharedUserBo& bo = impl_->w_gdn_z[(size_t) il];
    if (!bo.alloc(impl_->api, impl_->dev, b_bfp_bytes, 4, false)) return false;
    pack_q8_rows_to_bfp_b(n_z, k_in, static_cast<uint8_t*>(bo.host),
                          [&](int r) { return h_z.data() + (size_t) r * row_b; });
    if (impl_->api->sync_to_device(bo.bo, b_bfp_bytes, 0) != 0) {
        bo.release(impl_->api);
        return false;
    }
    impl_->weight_bytes_total += b_bfp_bytes;
    ++impl_->n_gdn_reg;
    return true;
}

bool XdnaLinearEngine::register_qsa_gate(int il, const void* w_q_dev, int n_head, int head_dim, int k_in, void* stream) {
    if (!active() || !(impl_->mask & kMaskQsaG)) return false;
    if (il < 0 || (size_t) il >= impl_->w_qsa_gate.size() || !w_q_dev) return false;
    if (n_head != 16 || head_dim != 256 || k_in != 2048) return false;

    const int n_total = 2 * n_head * head_dim;  // 8192 (even blocks=Q, odd blocks=Gate)
    const int n_gate = n_head * head_dim;       // 4096
    const size_t row_b = (size_t) (k_in / 32) * kQ8BlockBytes;
    const size_t q_bytes = (size_t) n_total * row_b;
    std::vector<uint8_t> h_wq(q_bytes);
    if (hipStreamSynchronize(static_cast<hipStream_t>(stream)) != hipSuccess ||
        hipMemcpy(h_wq.data(), w_q_dev, q_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }

    const size_t b_bfp_bytes = (size_t) n_gate * (size_t) kKChunk * 9u / 8u;
    SharedUserBo& bo = impl_->w_qsa_gate[(size_t) il];
    if (!bo.alloc(impl_->api, impl_->dev, b_bfp_bytes, 4, false)) return false;
    pack_q8_rows_to_bfp_b(n_gate, k_in, static_cast<uint8_t*>(bo.host), [&](int r) {
        const int h = r >> 8;
        const int d = r & 255;
        const int src_row = (h * 2 + 1) * 256 + d;  // odd head block = Gate!
        return h_wq.data() + (size_t) src_row * row_b;
    });
    if (impl_->api->sync_to_device(bo.bo, b_bfp_bytes, 0) != 0) {
        bo.release(impl_->api);
        return false;
    }
    impl_->weight_bytes_total += b_bfp_bytes;
    ++impl_->n_qsa_reg;
    return true;
}

bool XdnaLinearEngine::register_shexp(int il, const void* w_gate_dev, const void* w_up_dev, const void* w_down_dev,
                                      int n_ff, int n_embd, void* stream) {
    if (!active() || !(impl_->mask & kMaskShExp)) return false;
    if (il < 0 || (size_t) il >= impl_->w_sh_gu.size() || !w_gate_dev || !w_up_dev || !w_down_dev) return false;
    if (n_ff != 512 || n_embd != 2048) return false;

    const size_t gu_row_b = (size_t) (n_embd / 32) * kQ8BlockBytes;
    const size_t dn_row_b = (size_t) (n_ff / 32) * kQ8BlockBytes;
    const size_t g_bytes = (size_t) n_ff * gu_row_b;
    const size_t d_bytes = (size_t) n_embd * dn_row_b;
    std::vector<uint8_t> h_g(g_bytes), h_u(g_bytes), h_d(d_bytes);

    if (hipStreamSynchronize(static_cast<hipStream_t>(stream)) != hipSuccess ||
        hipMemcpy(h_g.data(), w_gate_dev, g_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_u.data(), w_up_dev, g_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_d.data(), w_down_dev, d_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }

    const size_t gu_bfp_bytes = (size_t) (2 * n_ff) * (size_t) kKChunk * 9u / 8u;
    const size_t dn_bfp_bytes = (size_t) n_embd * (size_t) kKChunk * 9u / 8u;
    SharedUserBo& bo_gu = impl_->w_sh_gu[(size_t) il];
    SharedUserBo& bo_dn = impl_->w_sh_dn[(size_t) il];
    if (!bo_gu.alloc(impl_->api, impl_->dev, gu_bfp_bytes, 4, false) ||
        !bo_dn.alloc(impl_->api, impl_->dev, dn_bfp_bytes, 4, false)) {
        bo_gu.release(impl_->api);
        bo_dn.release(impl_->api);
        return false;
    }
    pack_q8_rows_to_bfp_b(2 * n_ff, n_embd, static_cast<uint8_t*>(bo_gu.host), [&](int r) {
        return (r < n_ff) ? (h_g.data() + (size_t) r * gu_row_b) : (h_u.data() + (size_t) (r - n_ff) * gu_row_b);
    });
    pack_q8_rows_to_bfp_b(n_embd, n_ff, static_cast<uint8_t*>(bo_dn.host),
                          [&](int r) { return h_d.data() + (size_t) r * dn_row_b; });
    if (impl_->api->sync_to_device(bo_gu.bo, gu_bfp_bytes, 0) != 0 ||
        impl_->api->sync_to_device(bo_dn.bo, dn_bfp_bytes, 0) != 0) {
        bo_gu.release(impl_->api);
        bo_dn.release(impl_->api);
        return false;
    }
    impl_->weight_bytes_total += gu_bfp_bytes + dn_bfp_bytes;
    ++impl_->n_sh_reg;
    return true;
}

bool XdnaLinearEngine::has_gdn_z(int il) const noexcept {
    return active() && il >= 0 && (size_t) il < impl_->w_gdn_z.size() && impl_->w_gdn_z[(size_t) il].bo != nullptr;
}

bool XdnaLinearEngine::has_qsa_gate(int il) const noexcept {
    return active() && il >= 0 && (size_t) il < impl_->w_qsa_gate.size() && impl_->w_qsa_gate[(size_t) il].bo != nullptr;
}

bool XdnaLinearEngine::has_shexp(int il) const noexcept {
    return active() && il >= 0 && (size_t) il < impl_->w_sh_gu.size() && impl_->w_sh_gu[(size_t) il].bo != nullptr &&
           impl_->w_sh_dn[(size_t) il].bo != nullptr;
}

bool XdnaLinearEngine::submit_gdn_z(int il, const void* x_f16, int rows, int x_stride_h, void* pack_stream) {
    if (!has_gdn_z(il) || rows < kMinRows || rows > kMPad || !x_f16) return false;
    impl_->wait_idle();
    hip_npu_pack_a_f16(x_f16, impl_->bo_a.gpu, rows, x_stride_h, 0, kKChunk, pack_stream);
    if (hipEventRecord(impl_->ev_pack, static_cast<hipStream_t>(pack_stream)) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->req_kind = JobKind::kGdnZ;
        impl_->req_il = il;
        impl_->req_rows = rows;
        impl_->busy = true;
    }
    impl_->cv_req.notify_one();
    return true;
}

const uint16_t* XdnaLinearEngine::wait_gdn_z() {
    if (!active()) return nullptr;
    impl_->wait_idle();
    return impl_->last_ok ? static_cast<const uint16_t*>(impl_->bo_c_z.gpu) : nullptr;
}

bool XdnaLinearEngine::submit_qsa_gate(int il, const void* x_f16, int rows, int x_stride_h, void* pack_stream) {
    if (!has_qsa_gate(il) || rows < kMinRows || rows > kMPad || !x_f16) return false;
    impl_->wait_idle();
    hip_npu_pack_a_f16(x_f16, impl_->bo_a.gpu, rows, x_stride_h, 0, kKChunk, pack_stream);
    if (hipEventRecord(impl_->ev_pack, static_cast<hipStream_t>(pack_stream)) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->req_kind = JobKind::kQsaGate;
        impl_->req_il = il;
        impl_->req_rows = rows;
        impl_->busy = true;
    }
    impl_->cv_req.notify_one();
    return true;
}

const uint16_t* XdnaLinearEngine::wait_qsa_gate() {
    if (!active()) return nullptr;
    impl_->wait_idle();
    return impl_->last_ok ? static_cast<const uint16_t*>(impl_->bo_c_z.gpu) : nullptr;
}

bool XdnaLinearEngine::submit_shexp(int il, const void* x_f16, int rows, int x_stride_h, float clamp_limit,
                                    void* pack_stream) {
    if (!has_shexp(il) || rows < kMinRows || rows > kMPad || !x_f16) return false;
    impl_->wait_idle();
    impl_->shdn_buf_idx ^= 1;
    hip_npu_pack_a_f16(x_f16, impl_->bo_a.gpu, rows, x_stride_h, 0, kKChunk, pack_stream);
    if (hipEventRecord(impl_->ev_pack, static_cast<hipStream_t>(pack_stream)) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->req_kind = JobKind::kShExp;
        impl_->req_il = il;
        impl_->req_rows = rows;
        impl_->req_clamp = clamp_limit;
        impl_->req_shdn_slot = impl_->shdn_buf_idx;
        impl_->busy = true;
    }
    impl_->cv_req.notify_one();
    return true;
}

const uint16_t* XdnaLinearEngine::wait_shexp() {
    if (!active()) return nullptr;
    impl_->wait_idle();
    return impl_->last_ok ? static_cast<const uint16_t*>(impl_->bo_c_shdn[impl_->shdn_buf_idx].gpu) : nullptr;
}

void XdnaLinearEngine::warmup() {
    if (!active()) return;
    impl_->wait_idle();
    // Run 2 dummy dispatches on any registered weight BO to wake XDNA 2 firmware / clock before timed prefill.
    for (const auto& bo : impl_->w_sh_gu) {
        if (bo.bo) {
            for (int i = 0; i < 2; ++i)
                (void) impl_->api->run_sync(impl_->dev, STRATA_XDNA_INST_N1024, impl_->bo_a.bo, bo.bo, impl_->bo_c_shgu.bo);
            return;
        }
    }
    for (const auto& bo : impl_->w_gdn_z) {
        if (bo.bo) {
            for (int i = 0; i < 2; ++i)
                (void) impl_->api->run_sync(impl_->dev, STRATA_XDNA_INST_N4096, impl_->bo_a.bo, bo.bo, impl_->bo_c_z.bo);
            return;
        }
    }
    for (const auto& bo : impl_->w_qsa_gate) {
        if (bo.bo) {
            for (int i = 0; i < 2; ++i)
                (void) impl_->api->run_sync(impl_->dev, STRATA_XDNA_INST_N4096, impl_->bo_a.bo, bo.bo, impl_->bo_c_z.bo);
            return;
        }
    }
}

void XdnaLinearEngine::log_summary() const {
    if (!active()) return;
    std::fprintf(stderr,
                 "strata-poly: xdna-npu: active (mask=%d, gdn_z=%d, qsa_gate=%d, shexp=%d layers; "
                 "%.1f MiB BFP16 weights, 38.3 MiB GPU-mapped shared BOs)\n",
                 impl_->mask, impl_->n_gdn_reg, impl_->n_qsa_reg, impl_->n_sh_reg,
                 (double) impl_->weight_bytes_total / 1048576.0);
}

void npu_xdna_register_engine(const void* engine_key, XdnaLinearEngine* eng) {
    auto& r = xdna_registry();
    std::lock_guard<std::mutex> lk(r.mu);
    r.map[engine_key] = eng;
}

XdnaLinearEngine* npu_xdna_find_engine(const void* engine_key) {
    auto& r = xdna_registry();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = r.map.find(engine_key);
    return (it != r.map.end()) ? it->second : nullptr;
}

void npu_xdna_unregister_engine(const void* engine_key) {
    auto& r = xdna_registry();
    std::lock_guard<std::mutex> lk(r.mu);
    r.map.erase(engine_key);
}

}  // namespace strata::poly

#endif
