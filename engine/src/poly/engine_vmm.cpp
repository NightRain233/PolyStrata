// src/poly/engine_vmm.cpp - Engine VMM address reservation, VRAM pool claiming/release,
// KV headroom budgeting/reclaim hooks, WDDM/UMA VRAM guards, and VMM mapping/unmapping.
#include "engine_internal.hpp"
#include "cuda_hw_topo.hpp"
#include "cuda_uma.hpp"
#include "demote_reclaim.hpp"
#include "hip_hw_topo.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
#include "prefill_nvfp4_gemm.hpp"
#endif
#include "runtime.hpp"
#include "settled_mmq_policy.hpp"
#include "vmm_big_pool.hpp"
#include "vram_kv_fallback.hpp"
#include "vram_physical.hpp"
#include "wddm_runtime_floor.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(STRATA_USE_HIP)
#include <cwchar>
#include <pdh.h>
#endif
#endif
#if defined(__APPLE__)
#include <malloc/malloc.h>
#endif
#if defined(__linux__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::poly {
using namespace engine_detail;

namespace {

void cu_ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    const std::string msg = std::string(what) + ": " + (s ? s : "a CUDA driver error");
    if (is_fatal_gpu_error_text(s)) throw FatalGpuError(msg);
    throw std::runtime_error(msg);
}

#if defined(_WIN32) && defined(STRATA_USE_HIP)
// Adapter-wide WDDM Shared Usage from Windows PDH ("GPU Adapter Memory\Shared Usage"), sampled
// independently of STRATA_WDDM_OTHERS and rate-limited to 500 ms. Resets cached bytes to 0 on read failure.
bool win_hip_pdh_shared_usage(const uint8_t luid_bytes[8], uint64_t& shared_out) {
    using OpenQuery = PDH_STATUS(WINAPI*)(LPCWSTR, DWORD_PTR, PDH_HQUERY*);
    using AddCounter = PDH_STATUS(WINAPI*)(PDH_HQUERY, LPCWSTR, DWORD_PTR, PDH_HCOUNTER*);
    using Collect = PDH_STATUS(WINAPI*)(PDH_HQUERY);
    using Value = PDH_STATUS(WINAPI*)(PDH_HCOUNTER, DWORD, LPDWORD, PPDH_FMT_COUNTERVALUE);
    struct Card {
        LUID luid{};
        PDH_HCOUNTER shared_counter = nullptr;
        uint64_t shared_bytes = 0;
        ULONGLONG read_ms = 0;
    };
    LUID luid{};
    std::memcpy(&luid, luid_bytes, sizeof(luid));
    constexpr int kMaxCards = 16;
    static std::mutex mu;
    static bool tried = false;
    static AddCounter add = nullptr;
    static Collect collect = nullptr;
    static Value value = nullptr;
    static PDH_HQUERY query = nullptr;
    static Card cards[kMaxCards];
    static int n_cards = 0;
    std::lock_guard<std::mutex> lock(mu);
    if (!tried) {
        tried = true;
        HMODULE pdh = LoadLibraryW(L"pdh.dll");
        const auto open = pdh ? (OpenQuery) (void*) GetProcAddress(pdh, "PdhOpenQueryW") : nullptr;
        add = pdh ? (AddCounter) (void*) GetProcAddress(pdh, "PdhAddEnglishCounterW") : nullptr;
        collect = pdh ? (Collect) (void*) GetProcAddress(pdh, "PdhCollectQueryData") : nullptr;
        value = pdh ? (Value) (void*) GetProcAddress(pdh, "PdhGetFormattedCounterValue") : nullptr;
        if (!open || !add || !collect || !value || open(nullptr, 0, &query) != ERROR_SUCCESS) query = nullptr;
    }
    if (query == nullptr) return false;
    Card* card = nullptr;
    for (int i = 0; i < n_cards && card == nullptr; ++i)
        if (cards[i].luid.LowPart == luid.LowPart && cards[i].luid.HighPart == luid.HighPart) card = &cards[i];
    if (card == nullptr) {
        if (n_cards == kMaxCards) return false;
        card = &cards[n_cards++];
        card->luid = luid;
        wchar_t path[128];
        std::swprintf(path, 128, L"\\GPU Adapter Memory(luid_0x%08X_0x%08X_phys_0)\\Shared Usage",
                      (unsigned) luid.HighPart, (unsigned) luid.LowPart);
        if (add(query, path, 0, &card->shared_counter) != ERROR_SUCCESS) card->shared_counter = nullptr;
    }
    if (card->shared_counter == nullptr) return false;
    const ULONGLONG now = GetTickCount64();
    if (card->read_ms == 0 || now - card->read_ms >= 500) {
        PDH_FMT_COUNTERVALUE sv{};
        if (collect(query) != ERROR_SUCCESS ||
            value(card->shared_counter, PDH_FMT_LARGE, nullptr, &sv) != ERROR_SUCCESS ||
            sv.largeValue < 0) {
            card->shared_bytes = 0;
            card->read_ms = now;
            return false;
        }
        card->shared_bytes = (uint64_t) sv.largeValue;
        card->read_ms = now;
    }
    shared_out = card->shared_bytes;
    return true;
}
#endif

}  // namespace

// A container whose memory is not much more than the model's files.  The file cache cannot hold them beside
// the engine, so an answer reads experts from the disk: on a pod with 80 GiB and two RTX 3080s, GLM REAP50's
// 79 GB file wrote at 6 tokens/s where 20.  And the pod ended the engine with SIGKILL in half of its long reads,
// within 2% of the limit, with no OOM kill counted by the kernel.  Said once at load; the remedy is RAM.
void Engine::mind_memory() {
#ifdef __linux__
    if (split_ && lo_ > 0) return;   // the first card's engine says it for all of them
    static const char* const files[] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
    unsigned long long limit = 0;
    for (const char* path : files) {
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        if (std::fscanf(f, "%llu", &limit) != 1) limit = 0;   // "max" when there is none
        std::fclose(f);
        break;
    }
    if (limit == 0 || limit >= (1ULL << 50)) return;   // none, or one beyond any machine's RAM
    const uint64_t file = gg_->bytes() + (dg_ ? dg_->bytes() : 0);
    if (file + (8ULL << 30) <= limit) return;   // the engine and the rest of the container take a few GiB
    std::fprintf(stderr, "strata-poly: the model's files are %.1f GiB and the container has %.1f GiB: the file "
                         "cache cannot hold them beside the engine, so answers will read experts from the disk, "
                         "and the container may end the engine\n",
                 (double) file / (1 << 30), (double) limit / (1 << 30));
#endif
}

#if defined(STRATA_VMM_EQUAL_PIECES) || defined(STRATA_VMM_RELEASE_WITH_ADDRESSES)
// WSL2: ROCm reaches the card through librocdxg (/dev/dxg, and no /dev/kfd).  Read once.
static bool vmm_under_dxg() {
    static const bool on = [] {
        std::error_code ec;
        return std::filesystem::exists("/dev/dxg", ec) && !std::filesystem::exists("/dev/kfd", ec);
    }();
    return on;
}
#endif

#ifdef STRATA_VMM_EQUAL_PIECES
// Which reservations' pieces must all be of one size (hip_compat/cuda.h): 2 every one, under WSL2 (vmm_under_dxg());
// 1 the expert cache's only, on native ROCm 7.2.4 (/dev/kfd, an RX 9070 XT), which refuses its shorter last piece as
// WSL2 does, while the other reservations (attention caches, the staging buffer, a prompt's work memory) map as before
// there; 0 none.  STRATA_VMM_EQUAL_PIECES=all (or 1), =arena and =0 say it for any Linux HIP build.
static int vmm_equal_mode() {
    static const int mode = [] {
        if (const char* v = std::getenv("STRATA_VMM_EQUAL_PIECES"); v && v[0])
            return v[0] == '0' ? 0 : std::strcmp(v, "arena") == 0 ? 1 : 2;
        return vmm_under_dxg() ? 2 : 1;
    }();
    return mode;
}

namespace engine_detail {
bool arena_equal_pieces() { return vmm_equal_mode() >= 1; }
bool vmm_equal_pieces() { return vmm_equal_mode() == 2; }

// The size of every piece of a reservation of `reserved` bytes: `first`, the size of the piece it has, or for its
// first map the most units that divide the reservation and are no more than the piece asked for and the map's bytes.
// A map then covers a whole number of pieces, and the last one is no shorter than the others.  A map of any piece size
// (SIZE_MAX: the staging buffer, a read's rows) takes the divisor that maps the fewest units past the map's bytes, of
// 16 MiB or more where one maps at most half again as much (a piece is a file descriptor on ROCm), the larger on a tie:
// the most units would map a reservation of 100 units whole for a first map of 51.
size_t vmm_piece(size_t reserved, size_t first, size_t bytes, size_t piece, size_t unit) {
    if (first) return first;
    const size_t r = reserved / unit;
    if (piece == SIZE_MAX) {
        const size_t b = std::max<size_t>(up_to(std::min(bytes, reserved), unit) / unit, 1);
        const auto least = [&](size_t from) {   // {the divisor of r from `from` on that maps least past b, its excess}
            size_t best = r, past = up_to(b, r) - b;
            for (size_t k = r; k-- > from;)
                if (k > 0 && r % k == 0 && up_to(b, k) - b < past) best = k, past = up_to(b, k) - b;
            return std::pair<size_t, size_t>(best, past);
        };
        const auto wide = least(std::min<size_t>(r, (size_t(16) << 20) / unit));
        return (2 * wide.second <= b ? wide.first : least(1).first) * unit;
    }
    const size_t most = std::min(up_to(std::min(piece, reserved), unit), up_to(bytes, unit)) / unit;
    size_t k = std::max<size_t>(most, 1);
    while (k > 1 && r % k != 0) --k;
    return k * unit;
}
}  // namespace engine_detail
#endif

void Engine::vmm_reserve(Mapped& m, size_t bytes) {
    CUdeviceptr p = 0;
#ifdef STRATA_VMM_EQUAL_PIECES
    // with equal pieces, a whole number of their units
    m.reserved = up_to(std::max<size_t>(bytes, 1), pool_on_ ? pg_ : (m.equal || vmm_equal_pieces()) ? vmm_unit(grain_) : grain_);
#else
    m.reserved = up_to(std::max<size_t>(bytes, 1), pool_on_ ? pg_ : grain_);   // a whole number of pool handles
#endif
    cu_ck(cuMemAddressReserve(&p, m.reserved, 0, 0, 0), "reserving addresses for VRAM");
    m.base = p;
}

// The pool: `bytes` of VRAM as handles of pg_ bytes, kept until the engine ends.  Creating a handle takes its VRAM
// (measured on Windows HIP: the card's free figure drops at the create, before anything is mapped), so what is
// claimed here is the engine's from now on.  The card may have less: the pool is what it could give.
void Engine::vpool_claim(size_t bytes) {
    struct PublishVramCapGuard {
        const Engine* self;
        size_t before;
        ~PublishVramCapGuard() {
            if (self->vpool_bytes() != before) self->publish_vram_cap();
        }
    } vram_cap_guard{this, vpool_bytes()};
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    if (pg_big_ == 0) {
        vpool_.reserve(vpool_.size() + bytes / pg_ + 1);
        for (size_t got = 0; got + pg_ <= bytes; got += pg_) {
            CUmemGenericAllocationHandle h = 0;
            if (cuMemCreate(&h, pg_, &prop, 0) != CUDA_SUCCESS) {
                (void) cudaGetLastError();
                break;
            }
            vpool_.push_back(h);
        }
        return;
    }
    const VmmClaimSplit plan =
        plan_vmm_pool_claim(bytes, vpool_.size() * pg_, vpool_small_reserve_, pg_, pg_big_);
    vpool_.reserve(vpool_.size() + plan.n_small);
    for (size_t i = 0; i < plan.n_small; ++i) {
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, pg_, &prop, 0) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            return;
        }
        vpool_.push_back(h);
    }
    vpool_big_.reserve(vpool_big_.size() + plan.n_big);
    size_t big_made = 0;
    for (; big_made < plan.n_big; ++big_made) {
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, pg_big_, &prop, 0) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            break;
        }
        vpool_big_.push_back(h);
    }
    if (big_made < plan.n_big) {
        const size_t rem_small = (plan.n_big - big_made) * (pg_big_ / pg_);
        vpool_.reserve(vpool_.size() + rem_small);
        for (size_t i = 0; i < rem_small; ++i) {
            CUmemGenericAllocationHandle h = 0;
            if (cuMemCreate(&h, pg_, &prop, 0) != CUDA_SUCCESS) {
                (void) cudaGetLastError();
                break;
            }
            vpool_.push_back(h);
        }
    }
}

bool Engine::vpool_split_one_big() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    if (pg_big_ == 0 || pg_ == 0 || (pg_big_ % pg_) != 0 || vpool_big_.empty()) return false;
    const size_t ratio = pg_big_ / pg_;
    const CUmemGenericAllocationHandle big_h = (CUmemGenericAllocationHandle) vpool_big_.back();
    vpool_big_.pop_back();
    if (cuMemRelease(big_h) != CUDA_SUCCESS) {
        (void) cudaGetLastError();
        return !vpool_.empty();
    }
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    vpool_.reserve(vpool_.size() + ratio);
    for (size_t i = 0; i < ratio; ++i) {
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, pg_, &prop, 0) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            break;
        }
        vpool_.push_back(h);
    }
    return !vpool_.empty();
#else
    return false;
#endif
}

bool Engine::vram_cap_allows_vmm_add(size_t add_bytes) const {
    if (opt_.max_vram_mib <= 0 || add_bytes == 0) return true;
    const size_t net_new = pool_on_ ? (add_bytes > vpool_bytes() ? add_bytes - vpool_bytes() : 0u) : add_bytes;
    if (net_new == 0) return true;
    const uint64_t eff_cap = effective_max_vram_bytes(/*include_reserve=*/true);
    const uint64_t cap_avail = eff_cap > 0 ? vram_saturating_sub(eff_cap, engine_ledger_vram_bytes()) : 0u;
    return net_new <= cap_avail;
}

// The pool sized by what the OS lets this process have, where the OS says (Windows: the video memory budget).  The
// budget is not a constant: it fell from 7,383 to 6,975 MiB on an 8 GB card while this engine claimed 3.6 GiB, and a
// process that is over it has memory moved out to system RAM (150 MiB over: 2.4 GB moved, decode at 6 tokens/s).  So
// handles are created a step at a time and the budget and the usage are read again before each step, until what is
// left under the budget is `margin`: the room for what the engine allocates after the pool (recorded launches, library
// work space) and the desktop's growth.  False when there is no budget to read (elsewhere than Windows): the caller
// sizes the pool from the card's free VRAM.
bool Engine::vpool_claim_to_budget(size_t margin, size_t limit, size_t& claimed) {
    claimed = 0;
    const bool use_dxgi = !vram_physical_;
    uint8_t local_luid[8] = {};
    const void* luid_ptr = nullptr;
    uint64_t base_dxgi_usage = 0;
    uint64_t base_cuda_free = 0;
    if (use_dxgi) {
        if (luid_valid_) {
            luid_ptr = luid_;
        } else {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, device_) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            std::memcpy(local_luid, p.luid, sizeof(local_luid));
            luid_ptr = local_luid;
        }
        uint64_t budget = 0, usage = 0;
        std::string why;
        if (!strata::platform::gpu_local_memory_budget(luid_ptr, budget, usage, why)) return false;
        base_dxgi_usage = usage;
    }
    const size_t step = size_t(256) << 20;
    for (;;) {
        uint64_t budget = 0, usage = 0;
        bool dxgi_ok = false;
        if (use_dxgi) {
            std::string why;
            if (!strata::platform::gpu_local_memory_budget(luid_ptr, budget, usage, why)) break;
            dxgi_ok = true;
            if (claimed == 0) {
                base_dxgi_usage = usage;
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
                if (budget > 0) wddm_claim_budget_b_ = std::max<uint64_t>(wddm_claim_budget_b_, budget);
#endif
            }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
            if (!opt_.disable_wddm_cliff_cap && wddm_cliff_cap_ > 0) {
                if (should_clear_wddm_cliff_cap(true, budget, wddm_cliff_cap_, wddm_cliff_peak_b_)) {
                    wddm_cliff_cap_ = 0;
                    wddm_cliff_peak_b_ = 0;
                    wddm_claim_budget_b_ = budget;
                    wddm_claim_budget_ms_ = 0;
                } else {
                    budget = std::min<uint64_t>(budget, wddm_cliff_cap_);
                }
            }
#endif
            usage = effective_dxgi_usage_with_claimed(usage, base_dxgi_usage, (uint64_t) claimed);
        }
        size_t cuda_free_b = 0, cuda_total_b = 0;
        if (cudaMemGetInfo(&cuda_free_b, &cuda_total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        if (vram_physical_) {
            cuda_free_b = sizing_free_bytes(cuda_free_b);   // --vram-physical: the card's own free VRAM (NVML)
        } else {
            cuda_free_b = cuda_uma_clamp_free(cuda_free_b, cuda_total_b);
            if (claimed == 0) base_cuda_free = (uint64_t) cuda_free_b;
            cuda_free_b = (size_t) effective_cuda_free_with_claimed((uint64_t) cuda_free_b, base_cuda_free,
                                                                    (uint64_t) claimed);
        }
        if (opt_.max_vram_mib > 0) {
            const uint64_t eff_cap = effective_max_vram_bytes(/*include_reserve=*/true);
            const uint64_t cap_headroom =
                eff_cap > 0 ? vram_saturating_sub(eff_cap, engine_ledger_vram_bytes()) : 0u;
            const size_t cap_limit = static_cast<size_t>(
                std::min<uint64_t>(vram_saturating_add((uint64_t) vpool_bytes(), cap_headroom), (uint64_t) SIZE_MAX));
            limit = std::min(limit, cap_limit);
        }
        VpoolClaimStepInput in{};
        in.ignore_dxgi_budget = vram_physical_;
        in.dxgi_valid = dxgi_ok;
        in.dxgi_budget_bytes = budget;
        in.dxgi_usage_bytes = usage;
        in.cuda_free_bytes = cuda_free_b;
        in.margin_bytes = margin;
        in.page_bytes = pg_;
        in.step_bytes = step;
        in.current_pool_bytes = vpool_bytes();
        in.limit_bytes = limit;
        const size_t room = (size_t) compute_vpool_claim_step(in);
        if (room < pg_) break;
        const size_t before_bytes = vpool_bytes();
        vpool_claim(room);
        const size_t got_bytes = vpool_bytes() - before_bytes;
        claimed += got_bytes;
        if (got_bytes + pg_ <= room) break;   // the card had no more
    }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    if (use_dxgi && wddm_claim_budget_b_ > 0 && (claimed > 0 || wddm_claim_budget_ms_ == 0)) {
        const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        wddm_claim_budget_ms_ = std::max<int64_t>(1, now_ms);
    }
#endif
    return true;
}

bool Engine::vpool_release(size_t target_bytes, size_t* released_out, size_t max_bytes) {
    size_t released = 0;
#if !defined(STRATA_GPU_METAL)
    const size_t eff_target = std::min(target_bytes, max_bytes);
    if (pg_big_ == 0) {
        while (!vpool_.empty() && released < eff_target &&
               (max_bytes == SIZE_MAX || (max_bytes >= released && (max_bytes - released) >= pg_))) {
            const CUmemGenericAllocationHandle h = (CUmemGenericAllocationHandle) vpool_.back();
            vpool_.pop_back();
            cu_ck(cuMemRelease(h), "releasing VRAM");
            released += pg_;
        }
    } else {
        const VmmReleasePlan plan =
            plan_vmm_pool_release(target_bytes, vpool_.size(), vpool_big_.size(), pg_, pg_big_, max_bytes);
        for (size_t i = 0; i < plan.n_big && !vpool_big_.empty(); ++i) {
            const CUmemGenericAllocationHandle h = (CUmemGenericAllocationHandle) vpool_big_.back();
            vpool_big_.pop_back();
            cu_ck(cuMemRelease(h), "releasing VRAM");
            released += pg_big_;
        }
        for (size_t i = 0; i < plan.n_small && !vpool_.empty(); ++i) {
            const CUmemGenericAllocationHandle h = (CUmemGenericAllocationHandle) vpool_.back();
            vpool_.pop_back();
            cu_ck(cuMemRelease(h), "releasing VRAM");
            released += pg_;
        }
        if (plan.n_big_to_split > 0 && plan.n_small_after_split > 0 && !vpool_big_.empty()) {
            const size_t before_split_bytes = vpool_bytes();
            (void) vpool_split_one_big();
            const size_t after_split_bytes = vpool_bytes();
            const size_t split_net_released =
                before_split_bytes > after_split_bytes ? (before_split_bytes - after_split_bytes) : 0;
            released += split_net_released;
            const size_t split_small_equiv = pg_ > 0 ? (split_net_released / pg_) : 0;
            const size_t small_goal =
                plan.n_small_after_split > split_small_equiv ? (plan.n_small_after_split - split_small_equiv) : 0;
            for (size_t i = 0;
                 i < small_goal && !vpool_.empty() &&
                 (max_bytes == SIZE_MAX || (max_bytes >= released && (max_bytes - released) >= pg_));
                 ++i) {
                const CUmemGenericAllocationHandle h = (CUmemGenericAllocationHandle) vpool_.back();
                vpool_.pop_back();
                cu_ck(cuMemRelease(h), "releasing VRAM");
                released += pg_;
            }
        }
    }
#else
    (void) target_bytes;
    (void) max_bytes;
#endif
    if (released_out) *released_out = released;
    if (released > 0) publish_vram_cap();
    return released > 0;
}

// What the attention caches take for one step of their growth (cover() maps kv_grow() rows at a time across active
// and parked sequences): the room the pool keeps for the next one.
size_t Engine::kv_step_bytes() const {
    if (!vmm_ || !opt_.kv_grow) return 0;
    const size_t unit = pg_ ? pg_ : (grain_ ? grain_ : 1);
    const int64_t grow = kv_grow();
    size_t b = 0;
    auto add_kv = [&](const std::vector<Kv>& kvs) {
        for (const Kv& k : kvs) {
            b += up_to((size_t) ((grow + k.per - 1) / k.per) * k.bytes, unit);
        }
    };
    if (kv_vec_can_grow(opt_.kv_resident, kv_rows_, metal_hk_flat_prefill_active_)) add_kv(kv_);
    add_kv(kv_lazy_);
    for (const Seq& q : seqs_) {
        if (!q.kv.empty() && kv_vec_can_grow(opt_.kv_resident, q.kv_rows, /*metal_hk_flat_prefill_active=*/false)) {
            add_kv(q.kv);
        }
        if (!q.kv_lazy.empty()) add_kv(q.kv_lazy);
    }
    return b;
}

size_t Engine::total_kv_mapped_bytes() const {
    size_t b = 0;
    for (const Kv& k : kv_) b += k.mapped;
    for (const Kv& k : kv_lazy_) b += k.mapped;
    for (const Seq& q : seqs_) {
        for (const Kv& k : q.kv) b += k.mapped;
        for (const Kv& k : q.kv_lazy) b += k.mapped;
    }
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
    b += kv_cow_live_bytes_;
#endif
    return b;
}

size_t Engine::pool_bytes_total() const {
    return (slab_experts_enabled() ? slab_total_alloc() : arena_.mapped) + vpool_bytes() +
           total_kv_mapped_bytes() + stage_map_.mapped + carry_map_.mapped + prompt_map_.mapped + work_map_.mapped
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
           + cuda_agg_map_.mapped
#endif
        ;
}

size_t Engine::projected_step_kv_bytes(const int* seqs, int n, const int32_t* guesses,
                                       const int* multi_n_drafts) const {
#if defined(STRATA_GPU_METAL)
    if (!opt_.metal_balanced || !opt_.kv_grow) return 0;
    size_t peak_total = 0;
    size_t running_net = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || (s != bound_ && (size_t) s >= seqs_.size())) continue;
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (seqs[j] == s) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        const int64_t s_pos = (s == bound_) ? pos_ : seqs_[(size_t) s].pos;
        const int64_t s_kv_rows = (s == bound_) ? kv_rows_ : seqs_[(size_t) s].kv_rows;
        const bool s_has_cow = (s == bound_) ? (kv_cow_pfx_ != nullptr) : (seqs_[(size_t) s].kv_cow_pfx != nullptr);
        const int64_t s_pfx_len = s_has_cow ? ((s == bound_) ? kv_cow_pfx_len_ : seqs_[(size_t) s].kv_cow_pfx_len) : 0;
        const std::vector<Buf>& s_bufs = (s == bound_) ? bufs_ : seqs_[(size_t) s].bufs;
        const int m = multi_n_drafts ? (1 + std::max(0, multi_n_drafts[i])) : (guesses && guesses[i] >= 0 ? 2 : 1);
        const int64_t end = s_pos + m;
        if (s_bufs.empty() || end <= s_kv_rows) continue;
        if (opt_.kv_resident > 0 && s_kv_rows >= opt_.kv_resident) continue;
        const int64_t rows = kv_rows_for(end);
        const int64_t sfx_rows = s_has_cow
            ? metal_kv_cow_sfx_rows_for(end - s_pfx_len, std::max<int64_t>(0, opt_.max_context - s_pfx_len))
            : 0;
        std::vector<MetalCoverGrowthItem> items;
        items.reserve(s_bufs.size());
        for (const Buf& b : s_bufs) {
            if (b.per <= 0) continue;
            const int64_t target_rows = (s_has_cow && b.kv_cow) ? sfx_rows : rows;
            const size_t want = size_t((target_rows + b.per - 1) / b.per) * b.bytes;
            if (want > b.capacity) items.push_back({b.capacity, want});
        }
        if (items.empty()) continue;
        const MetalCoverSequentialPlan seq_plan = compute_metal_cover_sequential_peak(items);
        const size_t step_peak =
            seq_plan.peak_bytes > SIZE_MAX - running_net ? SIZE_MAX : running_net + seq_plan.peak_bytes;
        peak_total = std::max(peak_total, step_peak);
        running_net =
            seq_plan.net_delta_bytes > SIZE_MAX - running_net ? SIZE_MAX : running_net + seq_plan.net_delta_bytes;
    }
    return peak_total;
#else
    if (!vmm_ || !opt_.kv_grow) return 0;
    size_t total_more = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || (s != bound_ && (size_t) s >= seqs_.size())) continue;
        const int64_t s_pos = (s == bound_) ? pos_ : seqs_[(size_t) s].pos;
        const int64_t s_kv_rows = (s == bound_) ? kv_rows_ : seqs_[(size_t) s].kv_rows;
#if defined(STRATA_POLY_HAS_KV_COW)
        const bool s_has_cow = (s == bound_) ? (kv_cow_pfx_ != nullptr) : (seqs_[(size_t) s].kv_cow_pfx != nullptr);
        const int64_t s_pfx_len =
            s_has_cow ? ((s == bound_) ? kv_cow_pfx_len_ : seqs_[(size_t) s].kv_cow_pfx_len) : 0;
#endif
        const std::vector<Kv>& s_kv = (s == bound_) ? kv_ : seqs_[(size_t) s].kv;
        const std::vector<Kv>& s_kv_lazy = (s == bound_) ? kv_lazy_ : seqs_[(size_t) s].kv_lazy;
        const int m = multi_n_drafts ? (1 + std::max(0, multi_n_drafts[i])) : (guesses && guesses[i] >= 0 ? 2 : 1);
        const int64_t end = s_pos + m;
        auto project_vec = [&](const std::vector<Kv>& kvs, int64_t rows, bool apply_cow, int64_t sfx_rows) {
            for (const Kv& k : kvs) {
#if defined(STRATA_POLY_HAS_KV_COW)
                const size_t sz = (apply_cow && k.kv_cow)
                    ? (sfx_rows > 0 ? (size_t) ((sfx_rows + k.per - 1) / k.per) * k.bytes : 0)
                    : (size_t) ((rows + k.per - 1) / k.per) * k.bytes;
#else
                (void) apply_cow;
                (void) sfx_rows;
                const size_t sz = (size_t) ((rows + k.per - 1) / k.per) * k.bytes;
#endif
#ifdef STRATA_VMM_EQUAL_PIECES
                const size_t piece = pool_on_ ? pg_
                                     : !vmm_equal_pieces()
                                         ? grain_
                                         : vmm_piece(k.reserved, k.pieces.empty() ? 0 : k.pieces.front().second, sz,
                                                     (size_t) ((kv_grow() + k.per - 1) / k.per) * k.bytes, vmm_unit(grain_));
                const size_t want = sz ? std::min(up_to(sz, piece), k.reserved) : 0;
#else
                const size_t want = sz ? std::min(up_to(sz, pool_on_ ? pg_ : grain_), k.reserved) : 0;
#endif
                if (want > k.mapped) total_more += want - k.mapped;
            }
        };
        if (!s_kv_lazy.empty()) {
            const int64_t lrows = std::min<int64_t>(opt_.max_context, (end + kv_ahead() + kv_grow() - 1) / kv_grow() * kv_grow());
            project_vec(s_kv_lazy, lrows, false, 0);
        }
        if (s_kv.empty() || end <= s_kv_rows) continue;
        if (opt_.kv_resident > 0 && s_kv_rows >= opt_.kv_resident) continue;
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t rem_ctx = std::max<int64_t>(0, opt_.max_context - s_pfx_len);
        const int64_t sfx_rows = (s_has_cow && end > s_pfx_len && rem_ctx > 0)
            ? std::min<int64_t>(rem_ctx, kv_rows_for(end - s_pfx_len))
            : 0;
        project_vec(s_kv, kv_rows_for(end), s_has_cow, sfx_rows);
#else
        project_vec(s_kv, kv_rows_for(end), false, 0);
#endif
    }
    return total_more;
#endif
}

size_t Engine::projected_step_windows_kv_bytes(const int* seqs, const int* counts, int n) const {
#if defined(STRATA_GPU_METAL)
    if (!opt_.metal_balanced || !opt_.kv_grow) return 0;
    size_t peak_total = 0;
    size_t running_net = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || (s != bound_ && (size_t) s >= seqs_.size())) continue;
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (seqs[j] == s) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        const int64_t s_pos = (s == bound_) ? pos_ : seqs_[(size_t) s].pos;
        const int64_t s_kv_rows = (s == bound_) ? kv_rows_ : seqs_[(size_t) s].kv_rows;
        const bool s_has_cow = (s == bound_) ? (kv_cow_pfx_ != nullptr) : (seqs_[(size_t) s].kv_cow_pfx != nullptr);
        const int64_t s_pfx_len = s_has_cow ? ((s == bound_) ? kv_cow_pfx_len_ : seqs_[(size_t) s].kv_cow_pfx_len) : 0;
        const std::vector<Buf>& s_bufs = (s == bound_) ? bufs_ : seqs_[(size_t) s].bufs;
        const int m = counts[i];
        const int64_t end = s_pos + m;
        if (s_bufs.empty() || end <= s_kv_rows) continue;
        if (opt_.kv_resident > 0 && s_kv_rows >= opt_.kv_resident) continue;
        const int64_t rows = kv_rows_for(end);
        const int64_t sfx_rows = s_has_cow
            ? metal_kv_cow_sfx_rows_for(end - s_pfx_len, std::max<int64_t>(0, opt_.max_context - s_pfx_len))
            : 0;
        std::vector<MetalCoverGrowthItem> items;
        items.reserve(s_bufs.size());
        for (const Buf& b : s_bufs) {
            if (b.per <= 0) continue;
            const int64_t target_rows = (s_has_cow && b.kv_cow) ? sfx_rows : rows;
            const size_t want = size_t((target_rows + b.per - 1) / b.per) * b.bytes;
            if (want > b.capacity) items.push_back({b.capacity, want});
        }
        if (items.empty()) continue;
        const MetalCoverSequentialPlan seq_plan = compute_metal_cover_sequential_peak(items);
        const size_t step_peak =
            seq_plan.peak_bytes > SIZE_MAX - running_net ? SIZE_MAX : running_net + seq_plan.peak_bytes;
        peak_total = std::max(peak_total, step_peak);
        running_net =
            seq_plan.net_delta_bytes > SIZE_MAX - running_net ? SIZE_MAX : running_net + seq_plan.net_delta_bytes;
    }
    return peak_total;
#else
    if (!vmm_ || !opt_.kv_grow) return 0;
    size_t total_more = 0;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || (s != bound_ && (size_t) s >= seqs_.size())) continue;
        const int64_t s_pos = (s == bound_) ? pos_ : seqs_[(size_t) s].pos;
        const int64_t s_kv_rows = (s == bound_) ? kv_rows_ : seqs_[(size_t) s].kv_rows;
#if defined(STRATA_POLY_HAS_KV_COW)
        const bool s_has_cow = (s == bound_) ? (kv_cow_pfx_ != nullptr) : (seqs_[(size_t) s].kv_cow_pfx != nullptr);
        const int64_t s_pfx_len =
            s_has_cow ? ((s == bound_) ? kv_cow_pfx_len_ : seqs_[(size_t) s].kv_cow_pfx_len) : 0;
#endif
        const std::vector<Kv>& s_kv = (s == bound_) ? kv_ : seqs_[(size_t) s].kv;
        const std::vector<Kv>& s_kv_lazy = (s == bound_) ? kv_lazy_ : seqs_[(size_t) s].kv_lazy;
        const int m = counts[i];
        const int64_t end = s_pos + m;
        auto project_vec = [&](const std::vector<Kv>& kvs, int64_t rows, bool apply_cow, int64_t sfx_rows) {
            for (const Kv& k : kvs) {
#if defined(STRATA_POLY_HAS_KV_COW)
                const size_t sz = (apply_cow && k.kv_cow)
                    ? (sfx_rows > 0 ? (size_t) ((sfx_rows + k.per - 1) / k.per) * k.bytes : 0)
                    : (size_t) ((rows + k.per - 1) / k.per) * k.bytes;
#else
                (void) apply_cow;
                (void) sfx_rows;
                const size_t sz = (size_t) ((rows + k.per - 1) / k.per) * k.bytes;
#endif
#ifdef STRATA_VMM_EQUAL_PIECES
                const size_t piece = pool_on_ ? pg_
                                     : !vmm_equal_pieces()
                                         ? grain_
                                         : vmm_piece(k.reserved, k.pieces.empty() ? 0 : k.pieces.front().second, sz,
                                                     (size_t) ((kv_grow() + k.per - 1) / k.per) * k.bytes, vmm_unit(grain_));
                const size_t want = sz ? std::min(up_to(sz, piece), k.reserved) : 0;
#else
                const size_t want = sz ? std::min(up_to(sz, pool_on_ ? pg_ : grain_), k.reserved) : 0;
#endif
                if (want > k.mapped) total_more += want - k.mapped;
            }
        };
        if (!s_kv_lazy.empty()) {
            const int64_t lrows = std::min<int64_t>(opt_.max_context, (end + kv_ahead() + kv_grow() - 1) / kv_grow() * kv_grow());
            project_vec(s_kv_lazy, lrows, false, 0);
        }
        if (s_kv.empty() || end <= s_kv_rows) continue;
        if (opt_.kv_resident > 0 && s_kv_rows >= opt_.kv_resident) continue;
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t rem_ctx = std::max<int64_t>(0, opt_.max_context - s_pfx_len);
        const int64_t sfx_rows = (s_has_cow && end > s_pfx_len && rem_ctx > 0)
            ? std::min<int64_t>(rem_ctx, kv_rows_for(end - s_pfx_len))
            : 0;
        project_vec(s_kv, kv_rows_for(end), s_has_cow, sfx_rows);
#else
        project_vec(s_kv, kv_rows_for(end), false, 0);
#endif
    }
    return total_more;
#endif
}

VramBudgetConfig Engine::vram_budget_config() const {
    VramBudgetConfig cfg{};
    // Preserve poly.8's hysteresis deadband so normal post-load CUDA graph/cuBLAS allocations (~180-200 MiB)
    // and transient prompt buffers (take_prompt() leaves reserve_mib_/4) never trigger false panic shrink:
    //   - grow_reserve_bytes (`keep`): target headroom before growing the cache back.
    //     Explicit --vram-reserve-mib or tight host RAM honors the full reserve; otherwise half (min 128 MiB).
    //   - reserve_bytes (shrink floor): `keep / 2` (min 64 MiB), so only genuine external VRAM pressure shrinks
    //     the expert cache.
    WddmRuntimeMarginInput margin_in{};
    margin_in.wddm_small_gpu = wddm_small_gpu_;
    margin_in.wddm_cliff_cap = opt_.disable_wddm_cliff_cap ? 0 : wddm_cliff_cap_;
    margin_in.vram_physical = vram_physical_;
    margin_in.pool_claimed = pool_on_ && pool_claimed_;
    margin_in.ram_tight = ram_tight_;
    margin_in.explicit_reserve = opt_.vram_reserve_mib >= 0;
    margin_in.batch_on = opt_.batch > 0;
    margin_in.reserve_mib = reserve_mib_;
    margin_in.rec_room_mib = rec_room_mib_;
    const WddmRuntimeMargins margins = compute_wddm_runtime_margins(margin_in);
    const int keep_mib = margins.keep_mib;
    int shrink_mib = margins.shrink_mib;
#ifdef _WIN32
    constexpr bool kIsWin32 = true;
#else
    constexpr bool kIsWin32 = false;
#endif
    shrink_mib = cap_explicit_reserve_runtime_shrink_mib(
        shrink_mib, reserve_mib_, opt_.vram_reserve_mib >= 0, pool_on_ && pool_claimed_, kIsWin32);
    cfg.reserve_bytes = (uint64_t) std::max(shrink_mib, 0) << 20;
    cfg.grow_reserve_bytes = (uint64_t) std::max(keep_mib, 0) << 20;
    const uint64_t raw_max_vram = max_vram_mib_to_bytes(opt_.max_vram_mib);
    if (raw_max_vram > 0) {
        const uint64_t eff_max_vram = effective_max_vram_bytes(/*include_reserve=*/true);
        cfg.max_vram_bytes = eff_max_vram > 0 ? eff_max_vram : 1u;
    } else {
        cfg.max_vram_bytes = 0;
    }
    cfg.arena_hysteresis_bytes = kArenaPiece;
    cfg.poll_interval_ms = kDefaultVramPollIntervalMs;
    cfg.ignore_dxgi_budget = vram_physical_;
#ifdef _WIN32
    cfg.wddm_active = true;
    const char* wddm_env = std::getenv("STRATA_WDDM_MARGIN_MIB");
    if (wddm_env && *wddm_env) {
        cfg.wddm_floor_override = true;
        cfg.wddm_floor_bytes = parse_wddm_vram_floor_bytes(wddm_env);
    } else {
        // DXGI CurrentBudget already accounts for WDDM OS/DWM overhead; scale the default WDDM shrink floor to
        // the runtime shrink floor (capped at 1 GiB) so 8 GB cards do not double-count a 1 GiB reserve.
        cfg.wddm_floor_bytes = std::min<uint64_t>(cfg.reserve_bytes, kDefaultWddmVramFloorBytes);
    }
#else
    cfg.wddm_active = false;
    cfg.wddm_floor_bytes = kDefaultWddmVramFloorBytes;
#endif
    return cfg;
}

#ifdef _WIN32
bool Engine::query_dxgi_local_budget_win32(int64_t now_ms, uint64_t free_bytes, size_t extra_need_bytes,
                                           bool allow_dxgi_throttle, uint64_t& budget, uint64_t& usage,
                                           std::string& why) {
#if defined(STRATA_USE_HIP)
    const VramBudgetConfig cfg = vram_budget_config();
    const uint64_t pending_reclaim = dxgi_reclaim_.pending_bytes();
    if (allow_dxgi_throttle &&
        hip_dxgi_throttle_.try_reuse(now_ms, free_bytes, cfg.reserve_bytes, extra_need_bytes, pending_reclaim, budget,
                                     usage)) {
        return true;
    }
    const bool ok = strata::platform::gpu_local_memory_budget(luid_, budget, usage, why);
    if (!ok) {
        hip_dxgi_throttle_.reset();
        return false;
    }
    const uint64_t safety =
        vram_saturating_add(std::max<uint64_t>(cfg.reserve_bytes, cfg.wddm_floor_bytes), uint64_t(128) << 20);
    const uint64_t effective_cap =
        (cfg.max_vram_bytes > 0) ? std::min<uint64_t>(budget, cfg.max_vram_bytes) : budget;
    const bool near_pressure = (pending_reclaim > 0) || (vram_saturating_add(usage, safety) >= effective_cap);
    hip_dxgi_throttle_.record(now_ms, free_bytes, budget, usage, near_pressure);
    return true;
#else
    (void) now_ms;
    (void) free_bytes;
    (void) extra_need_bytes;
    (void) allow_dxgi_throttle;
    return strata::platform::gpu_local_memory_budget(luid_, budget, usage, why);
#endif
}
#endif

VramBudgetSnapshot Engine::query_vram_snapshot(size_t extra_need_bytes, bool force, bool allow_dxgi_throttle) {
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const size_t cur_kv_step = kv_step_bytes();
    if (!vram_limiter_.should_poll(now_ms, cur_kv_step, force)) {
        VramBudgetSnapshot cached = vram_limiter_.last_snapshot();
        cached.vpool_bytes = vpool_bytes();
        cached.kv_step_bytes = cur_kv_step;
        cached.extra_need_bytes = extra_need_bytes;
        cached.pending_dxgi_reclaim_bytes = dxgi_reclaim_.pending_bytes();
        cached.engine_used_bytes = engine_vram_used_bytes(&cached);
        return cached;
    }
    VramBudgetSnapshot snap{};
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    free_b = cuda_uma_clamp_free(free_b, total_b);
    free_b = hip_uma_guard_free_bytes(free_b, false);
    snap.cuda_free_bytes = free_b;
    snap.vpool_bytes = vpool_bytes();
    snap.kv_step_bytes = cur_kv_step;
    snap.extra_need_bytes = extra_need_bytes;
#ifdef _WIN32
    if (luid_valid_) {
        std::string why;
        snap.dxgi_valid = query_dxgi_local_budget_win32(
            now_ms, free_b, extra_need_bytes, allow_dxgi_throttle, snap.dxgi_budget_bytes, snap.dxgi_usage_bytes, why);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        if (snap.dxgi_valid && !vram_physical_ && !opt_.disable_wddm_cliff_cap && wddm_cliff_cap_ > 0) {
            if (should_clear_wddm_cliff_cap(snap.dxgi_valid, snap.dxgi_budget_bytes, wddm_cliff_cap_,
                                            wddm_cliff_peak_b_)) {
                wddm_cliff_cap_ = 0;
                wddm_cliff_peak_b_ = 0;
                wddm_claim_budget_b_ = 0;
                wddm_claim_budget_ms_ = 0;
            } else {
                snap.dxgi_budget_bytes = std::min<uint64_t>(snap.dxgi_budget_bytes, wddm_cliff_cap_);
            }
        }
#endif
    }
#else
    (void) allow_dxgi_throttle;
#endif
    snap.pending_dxgi_reclaim_bytes = dxgi_reclaim_.observe(snap.dxgi_valid, snap.dxgi_usage_bytes);
    snap.engine_used_bytes = engine_vram_used_bytes(&snap);
    vram_limiter_.record_poll(now_ms, cur_kv_step, snap);
    vram_last_actual_poll_ms_ = now_ms;
    vram_last_poll_free_bytes_ = snap.cuda_free_bytes;
    vram_last_poll_kv_mapped_bytes_ = total_kv_mapped_bytes();
    vram_last_poll_kv_step_bytes_ = cur_kv_step;
    vram_last_poll_ledger_bytes_ = engine_ledger_vram_bytes();
    return snap;
}

bool Engine::probe_wddm_stepwise_recovery(bool raw_ok0, uint64_t& raw_b0, VramBudgetConfig& cfg,
                                          bool& cliff_recovered) {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    if (!raw_ok0 || !luid_valid_ || vram_physical_) return false;
    uint64_t raw_b = 0, raw_u = 0;
    std::string why;
    const bool raw_ok = query_dxgi_local_budget_win32(0, 0, 0, /*allow_dxgi_throttle=*/false, raw_b, raw_u, why);
    const WddmStepwiseRecoveryDecision rec =
        evaluate_wddm_stepwise_recovery(raw_ok0, raw_b0, raw_ok, raw_b, raw_u, wddm_claim_budget_b_);
    if (!rec.recovered) return false;
    if (!opt_.disable_wddm_cliff_cap && rec.cliff_cap_candidate > 0) {
        record_wddm_cliff_cap(wddm_cliff_cap_, wddm_cliff_peak_b_, rec.cliff_cap_candidate, rec.cliff_peak_budget);
    }
    cliff_recovered = true;
    raw_b0 = rec.next_raw_b0;
    cfg = vram_budget_config();
    return true;
#else
    (void) raw_ok0;
    (void) raw_b0;
    (void) cfg;
    (void) cliff_recovered;
    return false;
#endif
}

size_t Engine::mind_card_vram_release_idle_vpool(VramBudgetConfig& cfg, VramBudgetSnapshot& snap,
                                                 VramPressureDecision& dec, size_t target, size_t& released,
                                                 bool& cliff_recovered) {
    if (!(pool_on_ && target > 0 && vpool_bytes() > 0)) {
        return target > released ? target - released : 0;
    }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    if (!vram_physical_ && luid_valid_ && target > 2 * kArenaPiece) {
        uint64_t raw_b0 = 0, raw_u0 = 0;
        std::string why0;
        const bool raw_ok0 =
            query_dxgi_local_budget_win32(0, 0, 0, /*allow_dxgi_throttle=*/false, raw_b0, raw_u0, why0) && raw_b0 > 0;
        size_t cur_need = target;
        for (int iter = 0; iter < 512 && cur_need > 0 && vpool_bytes() > 0; ++iter) {
            const bool pre_valid = snap.dxgi_valid;
            const uint64_t pre_usage = snap.dxgi_usage_bytes;
            size_t rel = 0;
            vpool_release(std::min(cur_need, 2 * kArenaPiece), &rel);
            if (rel == 0) break;
            released += rel;
            dxgi_reclaim_.note_reclaim(pre_valid, pre_usage, rel);
            sync_st("vram pressure");
            probe_wddm_stepwise_recovery(raw_ok0, raw_b0, cfg, cliff_recovered);
            snap = query_vram_snapshot(0, /*force=*/true);
            dec = evaluate_vram_budget(cfg, snap);
            if (dec.action != VramPressureAction::ShrinkAndFree) break;
            cur_need = (size_t) dec.shrink_target_bytes;
        }
        return (dec.action == VramPressureAction::ShrinkAndFree) ? (size_t) dec.shrink_target_bytes : 0;
    }
#else
    (void) cfg;
    (void) dec;
    (void) cliff_recovered;
#endif
    size_t rel = 0;
    vpool_release(target, &rel);
    released += rel;
    if (rel > 0) dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, rel);
    return target > released ? target - released : 0;
}

void Engine::mind_card_vram_shrink_arena_vram(VramBudgetConfig& cfg, VramBudgetSnapshot& snap, size_t need_arena,
                                              size_t& released, size_t& arena_released, bool& cliff_recovered) {
    if (need_arena == 0 || expert_cache_bytes() == 0) return;
    const size_t had = expert_cache_bytes();
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    if (should_run_wddm_stepwise_shrink(true, slab_experts_enabled(), vram_physical_, luid_valid_, need_arena,
                                        2 * kArenaPiece)) {
        // Stepwise shrink under WDDM (direct VMM and --vram-pool): if DXGI budget snap-collapsed from crossing
        // the multi-process contention cliff, freeing a few pieces restores full budget and preserves most cache.
        size_t cur_need = need_arena;
        uint64_t raw_b0 = 0, raw_u0 = 0;
        std::string why0;
        const bool raw_ok0 =
            query_dxgi_local_budget_win32(0, 0, 0, /*allow_dxgi_throttle=*/false, raw_b0, raw_u0, why0) && raw_b0 > 0;
        for (int iter = 0; iter < 512 && cur_need > 0 && expert_cache_bytes() > 0; ++iter) {
            const bool pre_valid = snap.dxgi_valid;
            const uint64_t pre_usage = snap.dxgi_usage_bytes;
            const size_t before_step = expert_cache_bytes();
            shrink_cache(std::min(cur_need, 2 * kArenaPiece));
            const size_t now_after = expert_cache_bytes();
            const size_t shrunk_step = before_step > now_after ? (before_step - now_after) : 0;
            if (shrunk_step == 0) break;
            size_t step_freed = shrunk_step;
            if (pool_on_) {
                size_t rel = 0;
                if (vpool_bytes() > 0) vpool_release(shrunk_step, &rel);
                released += rel;
                arena_released += rel;
                step_freed = rel;
            }
            if (step_freed > 0) dxgi_reclaim_.note_reclaim(pre_valid, pre_usage, step_freed);
            sync_st("vram pressure");
            probe_wddm_stepwise_recovery(raw_ok0, raw_b0, cfg, cliff_recovered);
            snap = query_vram_snapshot(0, /*force=*/true);
            const VramPressureDecision dec_now = evaluate_vram_budget(cfg, snap);
            if (dec_now.action != VramPressureAction::ShrinkAndFree) break;
            cur_need = (size_t) dec_now.shrink_target_bytes;
        }
        return;
    }
#else
    (void) cfg;
    (void) cliff_recovered;
#endif
    shrink_cache(need_arena);
    const size_t now_arena = expert_cache_bytes();
    size_t step_arena_released = 0;
    if (pool_on_ && now_arena < had && vpool_bytes() > 0) {
        size_t rel = 0;
        vpool_release(std::min(need_arena, had - now_arena), &rel);
        released += rel;
        arena_released += rel;
        step_arena_released = rel;
    }
    const uint64_t arena_freed = pool_on_ ? step_arena_released : (had > now_arena ? had - now_arena : 0);
    if (arena_freed > 0) {
        dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, arena_freed);
    }
}

struct Engine::KvReclaimScope {
    Engine& root;
    bool ro_verify;
    bool win_ro_verify;
    bool tree_verify;
    bool win_tree_verify;
    bool tree16_verify;
    bool win_tree16_verify;
    bool tree16_request_allowed;
    bool ro_step_verify_tree;
    bool ro_step_verify_tree16;
    int burst_n;
    bool burst_ro_verify;
    std::vector<int> saved_bound;
    explicit KvReclaimScope(Engine& caller)
        : root(caller.pipeline_root()),
          ro_verify(root.ro_verify_),
          win_ro_verify(root.win_ro_verify_),
          tree_verify(root.tree_verify_),
          win_tree_verify(root.win_tree_verify_),
          tree16_verify(root.tree16_verify_),
          win_tree16_verify(root.win_tree16_verify_),
          tree16_request_allowed(root.tree16_request_allowed_),
          ro_step_verify_tree(root.ro_step_verify_tree_),
          ro_step_verify_tree16(root.ro_step_verify_tree16_),
          burst_n(root.burst_n_),
          burst_ro_verify(root.burst_ro_verify_) {
        for (Engine* e = &root; e; e = e->next_.get()) {
            e->in_kv_reclaim_hook_ = true;
            saved_bound.push_back(e->bound_);
        }
    }
    ~KvReclaimScope() noexcept {
        size_t stage = 0;
        for (Engine* e = &root; e; e = e->next_.get(), ++stage) {
            if (stage < saved_bound.size() && e->bound_ != saved_bound[stage]) {
                try {
                    OnCard here(e->device_, e->split_);
                    e->hold(saved_bound[stage]);
                } catch (...) {
                }
            }
            e->in_kv_reclaim_hook_ = false;
        }
        root.ro_verify_ = ro_verify;
        root.win_ro_verify_ = win_ro_verify;
        root.tree_verify_ = tree_verify;
        root.win_tree_verify_ = win_tree_verify;
        root.tree16_verify_ = tree16_verify;
        root.win_tree16_verify_ = win_tree16_verify;
        root.tree16_request_allowed_ = tree16_request_allowed;
        root.ro_step_verify_tree_ = ro_step_verify_tree;
        root.ro_step_verify_tree16_ = ro_step_verify_tree16;
        root.burst_n_ = burst_n;
        root.burst_ro_verify_ = burst_ro_verify;
    }
    KvReclaimScope(const KvReclaimScope&) = delete;
    KvReclaimScope& operator=(const KvReclaimScope&) = delete;
};

size_t Engine::invoke_kv_reclaim_hook(size_t need_bytes, int protect_seq) {
    Engine& root = pipeline_root();
    if (!root.kv_reclaim_hook_ || in_kv_reclaim_hook_ || root.in_kv_reclaim_hook_ || win_ != 0 || root.win_ != 0 ||
        seqs_.size() <= 1) {
        return 0;
    }
    const bool single_stage = (&root == this && !next_);
    const int max_iters = std::max(1, (int) seqs_.size());
    size_t stage_freed_total = 0;
    for (int iter = 0; iter < max_iters; ++iter) {
        if (need_bytes > 0 && stage_freed_total >= need_bytes) break;
        if (need_bytes == 0 && iter > 0) break;
        stage_kv_reclaimed_bytes_ = 0;
        const size_t req = (need_bytes > stage_freed_total) ? (need_bytes - stage_freed_total) : 0;
        size_t total_freed = 0;
        {
            OnCard restore_caller(device_, split_);
            KvReclaimScope guard(*this);
            total_freed = root.kv_reclaim_hook_(req, protect_seq, root.active_protect_seqs_.data(),
                                                (int) root.active_protect_seqs_.size());
        }
        const size_t step_stage_freed =
            single_stage ? std::max(total_freed, stage_kv_reclaimed_bytes_) : stage_kv_reclaimed_bytes_;
        stage_freed_total =
            (stage_freed_total > SIZE_MAX - step_stage_freed) ? SIZE_MAX : (stage_freed_total + step_stage_freed);
        if (total_freed == 0) break;
    }
    return stage_freed_total;
}

void Engine::reserve_cold_all_with_reclaim(const int* seqs, const int* tokens, int n, int protect_seq) {
    Engine& root = pipeline_root();
    while (true) {
        try {
            reserve_cold_all(seqs, tokens, n);
            return;
        } catch (const KvFull&) {
            if (!root.paged_kv_reclaim_hook_ || in_kv_reclaim_hook_ || root.in_kv_reclaim_hook_ || win_ != 0 ||
                root.win_ != 0 || seqs_.size() <= 1) {
                throw;
            }
            size_t evicted = 0;
            {
                OnCard restore_caller(device_, split_);
                KvReclaimScope guard(*this);
                evicted = root.paged_kv_reclaim_hook_(protect_seq, root.active_protect_seqs_.data(),
                                                      (int) root.active_protect_seqs_.size());
            }
            if (evicted == 0) throw;
        }
    }
}

bool Engine::ensure_vram_for_kv(size_t more, bool allow_reclaim, int protect_seq
#if defined(STRATA_GPU_METAL)
                                , MetalPendingFreeSnapshot* persist_pending
#endif
) {
    const int effective_protect = (protect_seq == -2) ? bound_ : protect_seq;
    // A claimed pool's rows are taken from what it holds (below), on HIP: measured on an RX 5700 XT under Windows.  On
    // CUDA, Windows NVIDIA included, the claimed pool answers the pressure check as before.
#if defined(STRATA_USE_HIP)
    const bool held = pool_claimed_;
#else
    constexpr bool held = false;
#endif
    if (more == 0) {
#if defined(STRATA_GPU_METAL)
        if (persist_pending != nullptr) *persist_pending = metal_effective_pending_free();
#endif
        return true;
    }
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        metal_sync_memory();
        const auto query_headroom = [&]() -> MetalHeadroomBreakdown {
            size_t free_b = 0, total_b = 0;
            ck(cudaMemGetInfo(&free_b, &total_b), "checking Metal attention cache headroom");
            const size_t reserve = size_t(std::max(reserve_mib_, 256)) << 20;
            MetalHeadroomBreakdown hb = metal_host_headroom_breakdown(/*for_kv_admission=*/true);
            hb.vram_room = free_b > reserve ? free_b - reserve : 0;
            hb.room = std::min(hb.vram_room, hb.room);
            return hb;
        };
        std::optional<MetalPendingFreeGuard> local_free_guard;
        const auto record_pending = [&](const MetalPendingFreeSnapshot& snap) {
            if (!snap.has_pending()) return;
            if (!local_free_guard) local_free_guard.emplace(metal_pending_free_, snap);
            else metal_pending_free_ = snap;
        };
        std::optional<uint64_t> kv_pre_avail;
        MetalVmStats kv_pre_vm{};
        size_t kv_freed_total = 0;
        const auto finish = [&](bool ok) -> bool {
            if (persist_pending != nullptr) *persist_pending = metal_effective_pending_free();
            if (kv_freed_total > 0) {
                metal_uma_account_kv_alloc(kv_freed_total, /*alloc_bytes=*/0, kv_pre_avail, kv_pre_vm);
            }
            return ok;
        };
        MetalHeadroomBreakdown hb = query_headroom();
        bool uma_early_warn = false;
        const size_t initial_reclaim_need =
            allow_reclaim ? metal_kv_admission_reclaim_need(hb, more, &uma_early_warn) : size_t(0);
        if (hb.room >= more && initial_reclaim_need == 0) return finish(true);
        if (!allow_reclaim) return finish(false);
        if (hb.room < more && agg_work_ != nullptr) {
            const std::optional<uint64_t> agg_pre_avail = metal_host_available();
            const MetalVmStats agg_pre_vm = metal_vm_stats();
            const size_t before_alloc = metal_current_allocated_bytes();
            free_agg_work();
            const size_t after_alloc = metal_current_allocated_bytes();
            const size_t agg_freed = before_alloc > after_alloc ? before_alloc - after_alloc : 0;
            if (agg_freed > 0) {
                record_pending(metal_compose_kv_free_pending(agg_freed, agg_pre_avail, agg_pre_vm));
            }
            hb = query_headroom();
            if (hb.room >= more && metal_kv_admission_reclaim_need(hb, more, &uma_early_warn) == 0) return finish(true);
        }
        const size_t kv_reclaim_need = metal_kv_admission_reclaim_need(hb, more, &uma_early_warn);
        if (kv_reclaim_need > 0 && has_kv_reclaim_hook() && !in_kv_reclaim_hook_ && win_ == 0 &&
            pipeline_root().win_ == 0 && seqs_.size() > 1) {
            kv_pre_avail = metal_host_available();
            kv_pre_vm = metal_vm_stats();
            const size_t kv_freed = invoke_kv_reclaim_hook(kv_reclaim_need, effective_protect);
            if (kv_freed > 0) {
                kv_freed_total = kv_freed;
                metal_sync_memory();
                metal_uma_note_reclaim(/*freed_bytes=*/0, /*sync_mem=*/false);
                record_pending(metal_compose_kv_free_pending(kv_freed, kv_pre_avail, kv_pre_vm));
                hb = query_headroom();
                if (hb.room >= more) return finish(true);
            } else if (uma_early_warn) {
                metal_uma_note_reclaim(/*freed_bytes=*/0, /*sync_mem=*/false);
            }
        }
        if (hb.room >= more) return finish(true);
        if (exp_ && metal_evictable_cache_bytes() > 0) {
            const std::optional<uint64_t> pre_file_backed = metal_host_available();
            const MetalVmStats pre_vm = metal_vm_stats();
            const MetalPendingFreeSnapshot base_pending = metal_effective_pending_free();
            const size_t before_cache = metal_cache_bytes_;
            const size_t min_cut = metal_cache_bytes_ > kMetalShrinkHysteresisBytes ? kMetalShrinkHysteresisBytes : 0;
            const size_t budget_target = metal_compute_target_cache_bytes(/*for_runtime_mind=*/true);
            const size_t target =
                compute_metal_cover_shrink_target(metal_cache_bytes_, hb.room, more, min_cut, budget_target);
            metal_resize_cache(target);
            const auto update_wired_pending = [&]() {
                const size_t cache_freed = before_cache > metal_cache_bytes_ ? before_cache - metal_cache_bytes_ : 0;
                if (cache_freed == 0) return;
                record_pending(metal_compose_pending_free_snapshot(
                    base_pending, cache_freed, /*pageable_freed_bytes=*/0, pre_file_backed, pre_vm));
            };
            update_wired_pending();
            hb = query_headroom();
            for (int tries = 0; tries < 4 && hb.room < more && metal_cache_bytes_ > 0; ++tries) {
                const size_t prev = metal_cache_bytes_;
                const size_t need_more = more - hb.room;
                const size_t next_target = prev > need_more ? prev - need_more : 0;
                metal_resize_cache(next_target);
                if (metal_cache_bytes_ >= prev) break;
                update_wired_pending();
                hb = query_headroom();
            }
            metal_refresh_vm_baseline();
            metal_last_shrink_ms_ = metal_now_ms();
            if (hb.room >= more) return finish(true);
        }
        if (hb.room < more) {
            const MetalKvGrowthReclaimPlan plan =
                metal_kv_growth_reclaim_plan(more, hb.vram_room, hb.avail, hb.host_reserve, hb.cap_room);
            const std::optional<uint64_t> pre_file_backed = metal_host_available();
            const MetalVmStats pre_vm = metal_vm_stats();
            size_t host_cache_freed = 0;
            if (plan.host_cache_target > 0 && host_reclaim_hook_) {
                host_cache_freed = host_reclaim_hook_(plan.host_cache_target);
            }
            size_t scratch_freed = 0;
            const size_t scratch_target = plan.scratch_target_after_host_cache(host_cache_freed);
            if (scratch_target > 0 && !in_read_) {
                scratch_freed = shrink_host_ram(scratch_target);
            }
            if (host_cache_freed > 0 || scratch_freed > 0) {
#if defined(__APPLE__)
                if (host_cache_freed > 0) malloc_zone_pressure_relief(nullptr, 0);
#endif
                if (host_cache_freed > 0) {
                    record_pending(metal_compose_pending_free_snapshot(
                        metal_effective_pending_free(), /*wired_freed_bytes=*/0, host_cache_freed, pre_file_backed, pre_vm));
                }
                hb = query_headroom();
            }
        }
        return finish(hb.room >= more);
    }
#endif
    VramBudgetConfig cfg = vram_budget_config();
    VramBudgetSnapshot snap{};
    VramPressureDecision dec{};

    auto try_evict_nvfp4_prefill_scratch = [&]() -> bool {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        if (nvfp4_prefill::scratch_bytes(device_) == 0) return false;
        nvfp4_prefill::force_release_scratch(device_);
        nvfp4_prefill_dirty_ = false;
        return true;
#else
        return false;
#endif
    };

    if (pool_on_) {
        // Unmapped vpool_ handles are already allocated from CUDA VRAM and (once created/unmapped from arena_ on
        // Windows WDDM) already charged in snap.dxgi_usage_bytes: only the shortfall beyond vpool_bytes() requires
        // new OS/CUDA VRAM headroom, while only handles beyond `more` are spare to cuMemRelease().
        const auto refresh_pool_budget = [&]() {
            const size_t have = vpool_bytes();
            const size_t from_pool = std::min(have, more);
            snap = query_vram_snapshot(more - from_pool, /*force=*/true);
            snap.vpool_bytes = have - from_pool;
            dec = evaluate_vram_budget(cfg, snap);
        };
        const auto release_spare_vpool = [&]() {
            if (held || dec.action != VramPressureAction::ShrinkAndFree || vpool_bytes() <= more) return;
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
            if (!vram_physical_ && luid_valid_ && (size_t) dec.shrink_target_bytes > 2 * kArenaPiece) {
                const uint64_t cliff_cap_before = wddm_cliff_cap_;
                uint64_t raw_b0 = 0, raw_u0 = 0;
                std::string why0;
                const bool raw_ok0 =
                    query_dxgi_local_budget_win32(0, 0, 0, /*allow_dxgi_throttle=*/false, raw_b0, raw_u0, why0) &&
                    raw_b0 > 0;
                const uint64_t raw_b0_init = raw_b0;
                size_t cur_need = (size_t) dec.shrink_target_bytes;
                size_t step_released = 0;
                bool cliff_recovered = false;
                for (int iter = 0; iter < 512 && cur_need > 0 && vpool_bytes() > more; ++iter) {
                    const bool pre_valid = snap.dxgi_valid;
                    const uint64_t pre_usage = snap.dxgi_usage_bytes;
                    const size_t spare_now = vpool_bytes() - more;
                    size_t rel = 0;
                    vpool_release(std::min(spare_now, std::min(cur_need, 2 * kArenaPiece)), &rel, spare_now);
                    if (rel == 0) break;
                    step_released += rel;
                    dxgi_reclaim_.note_reclaim(pre_valid, pre_usage, rel);
                    sync_st("vram pressure");
                    probe_wddm_stepwise_recovery(raw_ok0, raw_b0, cfg, cliff_recovered);
                    refresh_pool_budget();
                    if (dec.action != VramPressureAction::ShrinkAndFree) break;
                    cur_need = (size_t) dec.shrink_target_bytes;
                }
                if (step_released > 0) {
                    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
                    wddm_hyst_.note_shrink(now_ms);
                }
                if (cliff_recovered) {
                    if (wddm_cliff_cap_ != cliff_cap_before) {
                        std::fprintf(stderr,
                                     "strata-poly: WDDM VRAM pool stepwise cliff cap recorded %llu MiB "
                                     "(kv-grow recovered from %llu MiB, peak %llu MiB)\n",
                                     (unsigned long long) (wddm_cliff_cap_ >> 20),
                                     (unsigned long long) (raw_b0_init >> 20),
                                     (unsigned long long) (wddm_cliff_peak_b_ >> 20));
                    }
                    wddm_claim_budget_b_ = 0;
                    wddm_claim_budget_ms_ = 0;
                }
                return;
            }
#endif
            const size_t spare = vpool_bytes() - more;
            const size_t rel_target = std::min(spare, (size_t) dec.shrink_target_bytes);
            if (rel_target > 0) {
                size_t rel = 0;
                vpool_release(rel_target, &rel, spare);
                dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, rel);
                refresh_pool_budget();
            }
        };
        refresh_pool_budget();
        if (allow_reclaim) {
            release_spare_vpool();
            if ((more > vpool_bytes() || dec.action == VramPressureAction::ShrinkAndFree) && carry_lent_) {
                finish_async_loan_return(true);
                if (up_) ck(cudaStreamSynchronize(cs(up_)), "a read's rows");
                if (rs_) ck(cudaStreamSynchronize(cs(rs_)), "a read's rows");
                if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "a read's rows");
                sync_st("a read's rows");
                const size_t before = vpool_bytes();
                vmm_unmap(carry_map_, 0);
                carry_lent_ = false;
                const size_t freed = vpool_bytes() > before ? vpool_bytes() - before : 0;
                const size_t used = more > before ? std::min(more - before, freed) : 0;
                carry_cut_ -= std::min(carry_cut_, used);
                refresh_pool_budget();
            }
            size_t need_pool = more > vpool_bytes() ? more - vpool_bytes() : 0;
            // A claimed pool's handles are allocated already: the card and Windows count them as used whether or not
            // they are mapped (on an RX 5700 XT, Windows' usage for the process stayed at 6,812 MiB while 1,068 MiB of
            // experts were unmapped into the pool).  Rows mapped from it take no VRAM that is not counted already, so
            // the growth takes from the expert cache only what the pool lacks, and succeeds once the pool holds it.
            // VRAM that other programs take is mind_vram()'s to give back, as it is without a growth.  Answering that
            // here as well took 1,068 MiB of experts for 44 MiB of rows on that card, and then refused the rows when
            // the free figure did not rise after the release.
            size_t need_shrink = held ? need_pool : std::max(need_pool, (size_t) dec.shrink_target_bytes);
            if (!held && dec.action == VramPressureAction::ShrinkAndFree && try_evict_nvfp4_prefill_scratch()) {
                refresh_pool_budget();
                release_spare_vpool();
                need_pool = more > vpool_bytes() ? more - vpool_bytes() : 0;
                need_shrink = held ? need_pool : std::max(need_pool, (size_t) dec.shrink_target_bytes);
            }
            while (need_shrink > 0 && has_kv_reclaim_hook() && !in_kv_reclaim_hook_ && win_ == 0 &&
                   pipeline_root().win_ == 0 && seqs_.size() > 1) {
                const size_t kv_freed = invoke_kv_reclaim_hook(need_shrink, effective_protect);
                if (kv_freed == 0) break;
                refresh_pool_budget();
                release_spare_vpool();
                need_pool = more > vpool_bytes() ? more - vpool_bytes() : 0;
                need_shrink = held ? need_pool : std::max(need_pool, (size_t) dec.shrink_target_bytes);
            }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
            const bool kv_wddm_stepwise =
                !held && dec.action == VramPressureAction::ShrinkAndFree &&
                should_run_wddm_stepwise_shrink(true, slab_experts_enabled(), vram_physical_, luid_valid_,
                                                (size_t) dec.shrink_target_bytes, 2 * kArenaPiece);
            if (kv_wddm_stepwise) {
                if (exp_ && need_pool > 0 && expert_cache_bytes() > 0) {
                    shrink_cache(need_pool);
                    refresh_pool_budget();
                }
                // Release any piece-rounded spare in vpool_ - more before shrinking arena_ a second time.
                release_spare_vpool();
                const size_t pressure_need =
                    (dec.action == VramPressureAction::ShrinkAndFree) ? (size_t) dec.shrink_target_bytes : 0;
                if (exp_ && pressure_need > 0 && expert_cache_bytes() > 0) {
                    if (should_run_wddm_stepwise_shrink(true, slab_experts_enabled(), vram_physical_, luid_valid_,
                                                        pressure_need, 2 * kArenaPiece)) {
                        const uint64_t cliff_cap_before = wddm_cliff_cap_;
                        uint64_t raw_b0 = 0, raw_u0 = 0;
                        std::string why0;
                        const bool raw_ok0 =
                            query_dxgi_local_budget_win32(0, 0, 0, /*allow_dxgi_throttle=*/false, raw_b0, raw_u0,
                                                          why0) &&
                            raw_b0 > 0;
                        const uint64_t raw_b0_init = raw_b0;
                        size_t cur_need = pressure_need;
                        size_t kv_step_released = 0;
                        bool kv_cliff_recovered = false;
                        for (int iter = 0; iter < 512 && cur_need > 0 && expert_cache_bytes() > 0; ++iter) {
                            const bool pre_valid = snap.dxgi_valid;
                            const uint64_t pre_usage = snap.dxgi_usage_bytes;
                            const size_t before_step = expert_cache_bytes();
                            shrink_cache(std::min(cur_need, 2 * kArenaPiece));
                            const size_t now_after = expert_cache_bytes();
                            const size_t shrunk_step = before_step > now_after ? (before_step - now_after) : 0;
                            if (shrunk_step == 0) break;
                            const size_t spare_now = vpool_bytes() > more ? (vpool_bytes() - more) : 0;
                            size_t rel = 0;
                            if (spare_now > 0) {
                                vpool_release(std::min(shrunk_step, spare_now), &rel, spare_now);
                                kv_step_released += rel;
                            }
                            if (rel > 0) dxgi_reclaim_.note_reclaim(pre_valid, pre_usage, rel);
                            sync_st("vram pressure");
                            probe_wddm_stepwise_recovery(raw_ok0, raw_b0, cfg, kv_cliff_recovered);
                            refresh_pool_budget();
                            if (dec.action != VramPressureAction::ShrinkAndFree) break;
                            cur_need = (size_t) dec.shrink_target_bytes;
                        }
                        if (kv_step_released > 0) {
                            const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
                            wddm_hyst_.note_shrink(now_ms);
                        }
                        if (kv_cliff_recovered) {
                            if (wddm_cliff_cap_ != cliff_cap_before) {
                                std::fprintf(stderr,
                                             "strata-poly: WDDM VRAM pool stepwise cliff cap recorded %llu MiB "
                                             "(kv-grow recovered from %llu MiB, peak %llu MiB)\n",
                                             (unsigned long long) (wddm_cliff_cap_ >> 20),
                                             (unsigned long long) (raw_b0_init >> 20),
                                             (unsigned long long) (wddm_cliff_peak_b_ >> 20));
                            }
                            wddm_claim_budget_b_ = 0;
                            wddm_claim_budget_ms_ = 0;
                        }
                    } else {
                        shrink_cache(pressure_need);
                        refresh_pool_budget();
                    }
                }
            } else
#endif
            if (exp_ && need_shrink > 0 && expert_cache_bytes() > 0) {
                shrink_cache(need_shrink);
                refresh_pool_budget();
            }
            if (more > vpool_bytes() && stage_lent_) {
                finish_async_loan_return(true);
                if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
                sync_st("the expert staging buffer");
                drop_ring_next();
                const size_t before = vpool_bytes();
                vmm_unmap(stage_map_, stage_narrow_ + 256 + kTail);
                stage_bytes_ = stage_narrow_;
                stage_two_ = false;
                staged_il_ = -1;
                ring_il_ = -1;
                for (Ahead& g : ahead_) g.il = -1;
                stage_lent_ = false;
                const size_t freed = vpool_bytes() > before ? vpool_bytes() - before : 0;
                const size_t used = more > before ? std::min(more - before, freed) : 0;
                stage_cut_ -= std::min(stage_cut_, used);
                refresh_pool_budget();
            }
            release_spare_vpool();
            if (more > vpool_bytes() && pool_claimed_ && !dec.can_cover_need && try_evict_nvfp4_prefill_scratch()) {
                refresh_pool_budget();
            }
            if (more > vpool_bytes() && pool_claimed_ && dec.can_cover_need) {
                size_t claimed = 0;
                if (stage_pool_bytes_ > 0) {
                    const size_t stage_cap = up_to(stage_pool_bytes_, pg_);
                    const size_t held_total = pool_bytes_total();
                    const size_t room = stage_cap > held_total ? stage_cap - held_total : 0;
                    const size_t add = std::min(room, more - vpool_bytes());
                    if (add >= pg_) {
                        vpool_claim_to_budget(dec.effective_margin_bytes, vpool_bytes() + add, claimed);
                        dxgi_reclaim_.note_alloc(claimed);
                        refresh_pool_budget();
                    }
                } else {
                    const size_t target_pool = std::max(pool_cap_bytes_, vpool_bytes() + (more - vpool_bytes()));
                    vpool_claim_to_budget(dec.effective_margin_bytes, target_pool, claimed);
                    dxgi_reclaim_.note_alloc(claimed);
                    refresh_pool_budget();
                }
            }
        }
#if defined(STRATA_USE_HIP)
        if (held) return vpool_bytes() >= more;   // held already: mapping it needs no free VRAM
#else
        if (pool_claimed_ && vpool_bytes() < more) return false;
        if (!pool_claimed_ && stage_pool_bytes_ > 0 &&
            pool_bytes_total() + (more > vpool_bytes() ? more - vpool_bytes() : 0) > up_to(stage_pool_bytes_, pg_))
            return false;
#endif
        if (!kv_growth_fallback_fits(cfg, snap, dec, more, vpool_bytes(), /*pool_on=*/true)) {
            if (!allow_reclaim || !try_evict_nvfp4_prefill_scratch()) return false;
            refresh_pool_budget();
            if (!kv_growth_fallback_fits(cfg, snap, dec, more, vpool_bytes(), /*pool_on=*/true)) {
                return false;
            }
        }
        return true;
    }

    snap = query_vram_snapshot(more, /*force=*/true);
    dec = evaluate_vram_budget(cfg, snap);

    if (allow_reclaim && (exp_ || carry_lent_ || stage_lent_ || has_kv_reclaim_hook())) {
        size_t held = expert_cache_bytes() + other_rows();
        for (const Kv& k : kv_) held += k.mapped;
        for (const Kv& k : kv_lazy_) held += k.mapped;
        const bool over_budget = budget_ > 0 && held + more > budget_;
        if (carry_lent_ && (over_budget || dec.action == VramPressureAction::ShrinkAndFree)) {
            finish_async_loan_return(true);
            if (up_) ck(cudaStreamSynchronize(cs(up_)), "a read's rows");
            if (rs_) ck(cudaStreamSynchronize(cs(rs_)), "a read's rows");
            if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "a read's rows");
            sync_st("a read's rows");
            const size_t had_carry = carry_map_.mapped;
            vmm_unmap(carry_map_, 0);
            carry_lent_ = false;
            if (had_carry > carry_map_.mapped) {
                dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, had_carry - carry_map_.mapped);
            }
            budget_ += carry_cut_;
            carry_cut_ -= std::min(carry_cut_, more);
            snap = query_vram_snapshot(more, /*force=*/true);
            dec = evaluate_vram_budget(cfg, snap);
        }
        size_t cut = (budget_ > 0 && held + more > budget_) ? held + more - budget_ : 0;
        if (stage_pool_bytes_ > 0 && held + more > stage_pool_bytes_) {
            cut = std::max(cut, held + more - stage_pool_bytes_);
        }
        if (dec.action == VramPressureAction::ShrinkAndFree) {
            cut = std::max(cut, (size_t) dec.shrink_target_bytes);
        }
        if (cut > 0 && try_evict_nvfp4_prefill_scratch()) {
            snap = query_vram_snapshot(more, /*force=*/true);
            dec = evaluate_vram_budget(cfg, snap);
            cut = (budget_ > 0 && held + more > budget_) ? held + more - budget_ : 0;
            if (stage_pool_bytes_ > 0 && held + more > stage_pool_bytes_) {
                cut = std::max(cut, held + more - stage_pool_bytes_);
            }
            if (dec.action == VramPressureAction::ShrinkAndFree) {
                cut = std::max(cut, (size_t) dec.shrink_target_bytes);
            }
        }
        while (cut > 0 && has_kv_reclaim_hook() && !in_kv_reclaim_hook_ && win_ == 0 &&
               pipeline_root().win_ == 0 && seqs_.size() > 1) {
            const size_t kv_freed = invoke_kv_reclaim_hook(cut, effective_protect);
            if (kv_freed == 0) break;
            dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, kv_freed);
            held = expert_cache_bytes() + other_rows();
            for (const Kv& k : kv_) held += k.mapped;
            for (const Kv& k : kv_lazy_) held += k.mapped;
            snap = query_vram_snapshot(more, /*force=*/true);
            dec = evaluate_vram_budget(cfg, snap);
            cut = (budget_ > 0 && held + more > budget_) ? held + more - budget_ : 0;
            if (stage_pool_bytes_ > 0 && held + more > stage_pool_bytes_) {
                cut = std::max(cut, held + more - stage_pool_bytes_);
            }
            if (dec.action == VramPressureAction::ShrinkAndFree) {
                cut = std::max(cut, (size_t) dec.shrink_target_bytes);
            }
        }
        if (exp_ && cut > 0 && expert_cache_bytes() > 0) {
            const size_t had_cache = expert_cache_bytes();
            shrink_cache(cut);
            const size_t now_cache = expert_cache_bytes();
            if (had_cache > now_cache) {
                dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, had_cache - now_cache);
            }
            snap = query_vram_snapshot(more, /*force=*/true);
            dec = evaluate_vram_budget(cfg, snap);
        }
        if (stage_lent_ && dec.action == VramPressureAction::ShrinkAndFree) {
            finish_async_loan_return(true);
            if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
            sync_st("the expert staging buffer");
            drop_ring_next();
            const size_t had_stage = stage_map_.mapped;
            vmm_unmap(stage_map_, stage_narrow_ + 256 + kTail);
            if (had_stage > stage_map_.mapped) {
                dxgi_reclaim_.note_reclaim(snap.dxgi_valid, snap.dxgi_usage_bytes, had_stage - stage_map_.mapped);
            }
            stage_bytes_ = stage_narrow_;
            stage_two_ = false;
            staged_il_ = -1;
            ring_il_ = -1;
            for (Ahead& g : ahead_) g.il = -1;
            stage_lent_ = false;
            budget_ += stage_cut_;
            stage_cut_ -= std::min(stage_cut_, more);
            snap = query_vram_snapshot(more, /*force=*/true);
            dec = evaluate_vram_budget(cfg, snap);
        }
    }
    if (stage_pool_bytes_ > 0) {
        size_t held_now = expert_cache_bytes() + other_rows();
        for (const Kv& k : kv_) held_now += k.mapped;
        if (held_now + more > stage_pool_bytes_) return false;
    }
    if (!kv_growth_fallback_fits(cfg, snap, dec, more, /*vpool_bytes=*/0, /*pool_on=*/false)) {
        if (!allow_reclaim || !try_evict_nvfp4_prefill_scratch()) return false;
        snap = query_vram_snapshot(more, /*force=*/true);
        dec = evaluate_vram_budget(cfg, snap);
        if (!kv_growth_fallback_fits(cfg, snap, dec, more, /*vpool_bytes=*/0, /*pool_on=*/false)) {
            return false;
        }
    }
    return true;
}

// ROCm on Linux maps a piece through amdgpu's GEM_VA call (the handle's dmabuf, imported into the render node and
// given its address there), which queues the page-table update and returns.  A graphics job waits for that update
// when it is submitted; a kernel launched from a user-mode queue waits for nothing.  Where amdgpu writes a compute
// VM's page tables with SDMA jobs and not from the CPU - a card whose BAR does not cover its VRAM, so a PC without
// Resizable BAR (amdgpu's vm_update_mode) - the kernel that touches the piece next can run before its pages are
// there: "Memory Fault Error ... kernel: __amd_rocclr_fillBufferAligned", and "an illegal memory access" from every
// call after it.
//
// An ordinary allocation is mapped by KFD's own call, which waits for its page-table job, queued behind the VM's
// earlier ones, and then flushes the TLB.  One made and freed here is the wait, for as long as the kernel takes.  It
// has to reach the kernel: 4 MiB does, 64 KiB came out of a block ROCm already held and waited for nothing.  A card
// with no VRAM left for it gets 20 ms.  STRATA_VMM_SETTLE=0 leaves the wait out, to see the fault.
void Engine::vmm_settle() {
#ifdef STRATA_VMM_MAP_SETTLES
    static const bool off = [] {
        const char* v = std::getenv("STRATA_VMM_SETTLE");
        return v && v[0] == '0';
    }();
    if (off) return;
    OnCard here(device_, split_);
    bool flushed = false;
    for (const size_t probe_bytes : {hip_detail::kHipTlbFlushPrimaryBytes, hip_detail::kHipTlbFlushFallbackBytes}) {
        void* p = nullptr;
        if (cudaMalloc(&p, probe_bytes) == cudaSuccess && p != nullptr) {
            ck(cudaFree(p), "waiting for a VRAM mapping");
            flushed = true;
            break;
        }
        (void) cudaGetLastError();
    }
    if (!flushed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
#endif
}

// VRAM for the first `bytes` of m, in pieces of at most `piece` bytes.  Throws std::runtime_error.
void Engine::vmm_map(Mapped& m, size_t bytes, size_t piece, const char* what) {
    struct PublishVramCapGuard {
        const Engine* self;
        const Mapped& mapped;
        size_t before;
        ~PublishVramCapGuard() {
            if (mapped.mapped != before) self->publish_vram_cap();
        }
    } vram_cap_guard{this, m, m.mapped};
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    if (pool_on_ && pg_big_ > 0) {
        bytes = std::min(up_to(bytes, pg_), m.reserved);
        if (m.mapped >= bytes) return;
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        CUmemAccessDesc access = {};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        const bool allow_big = vmm_is_bulk_region(m);
        // arena_ is zeroed immediately by fill_expert_cache() / grow_cache(); stage_map_ is written before read.
        const bool skip_zero = (&m == &stage_map_) || (&m == &arena_);

        const size_t call_start_mapped = m.mapped;
        const size_t call_start_pieces = m.pieces.size();
        auto rollback_to = [&](size_t target_pieces) {
            while (m.pieces.size() > target_pieces) {
                const auto [ph, pn] = m.pieces.back();
                m.mapped -= pn;
                m.pieces.pop_back();
                cuMemUnmap(m.base + m.mapped, pn);
                vpool_push_handle(ph, pn);
            }
        };

        for (;;) {
            const size_t start_mapped = m.mapped;
            const size_t start_pieces = m.pieces.size();
            if (pool_claimed_ && &m != &arena_) {
                // Fail fast before splitting any big handles when total pool capacity cannot satisfy the map.
                const VmmMapPlan plan = plan_vmm_map_pieces(bytes - start_mapped, allow_big, vpool_.size(),
                                                            vpool_big_.size(), pg_, pg_big_);
                if (!plan.ok) {
                    const size_t have_b = vpool_bytes();
                    const size_t short_b = (bytes - start_mapped) > have_b ? ((bytes - start_mapped) - have_b) : pg_;
                    rollback_to(call_start_pieces);
                    throw std::runtime_error("no VRAM for " + std::string(what) + " (" +
                                             std::to_string(short_b >> 20) + " MiB more)");
                }
            }

            size_t short_n = 0;
            // For arena_, place any needed small (pg_) handles at the bottom (lowest offset, permanently
            // resident hot experts) and all big (pg_big_) handles at the top/shrinkable LIFO tail so
            // shrink_cache() / vmm_unmap() pops pg_big_ handles from pieces.back() straight into vpool_big_.
            const size_t small_head_bytes =
                (&m == &arena_)
                    ? plan_vmm_arena_small_head_bytes(bytes - start_mapped, vpool_.size(), vpool_big_.size(), pg_, pg_big_)
                    : 0;
            const size_t small_head_end = start_mapped + small_head_bytes;
            while (m.mapped < bytes) {
                const bool want_small_head = (m.mapped < small_head_end);
                const size_t rem = bytes - m.mapped;
                size_t n = 0;
                CUmemGenericAllocationHandle h = 0;
                if (!want_small_head && allow_big && rem >= pg_big_ && !vpool_big_.empty()) {
                    n = pg_big_;
                    h = (CUmemGenericAllocationHandle) vpool_big_.back();
                    vpool_big_.pop_back();
                } else if (!want_small_head && allow_big && rem >= pg_big_ && !pool_claimed_ && vpool_.empty()) {
                    if (cuMemCreate(&h, pg_big_, &prop, 0) == CUDA_SUCCESS) {
                        n = pg_big_;
                    } else {
                        (void) cudaGetLastError();
                        n = std::min(rem, pg_);
                        if (cuMemCreate(&h, n, &prop, 0) != CUDA_SUCCESS) {
                            (void) cudaGetLastError();
                            short_n = n;
                            break;
                        }
                    }
                } else {
                    n = std::min(want_small_head ? (small_head_end - m.mapped) : rem, pg_);
                    if (!vpool_.empty()) {
                        h = (CUmemGenericAllocationHandle) vpool_.back();
                        vpool_.pop_back();
                    } else if (!vpool_big_.empty() && vpool_split_one_big() && !vpool_.empty()) {
                        h = (CUmemGenericAllocationHandle) vpool_.back();
                        vpool_.pop_back();
                    } else if (pool_claimed_) {
                        short_n = n;
                        break;
                    } else if (cuMemCreate(&h, n, &prop, 0) != CUDA_SUCCESS) {
                        (void) cudaGetLastError();
                        short_n = n;
                        break;
                    }
                }
                const CUdeviceptr at = m.base + m.mapped;
                const CUresult mapped = cuMemMap(at, n, 0, h, 0);
                if (mapped != CUDA_SUCCESS) {
                    vpool_push_handle(h, n);
                    rollback_to(&m == &arena_ ? start_pieces : call_start_pieces);
                    cu_ck(mapped, "mapping VRAM");
                }
                m.pieces.emplace_back(h, n);
                m.mapped += n;
            }

            if (short_n > 0 && &m != &arena_) {
                rollback_to(call_start_pieces);
                throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(short_n >> 20) +
                                         " MiB more)");
            }

            if (m.mapped > start_mapped) {
                const CUresult acc = cuMemSetAccess(m.base + start_mapped, m.mapped - start_mapped, &access, 1);
                if (acc != CUDA_SUCCESS) {
                    (void) cudaGetLastError();
                    // Fall back to per-piece cuMemSetAccess so a single failing handle does not roll back
                    // and destroy an already-mappable prefix (e.g. --vram-physical #579 or partial arena_).
                    size_t committed_end = start_mapped;
                    size_t committed_pieces = start_pieces;
                    size_t failed_n = m.pieces.back().second;
                    bool piece_failed = false;
                    for (size_t i = start_pieces; i < m.pieces.size(); ++i) {
                        const size_t pn = m.pieces[i].second;
                        const CUresult pacc = cuMemSetAccess(m.base + committed_end, pn, &access, 1);
                        if (pacc != CUDA_SUCCESS) {
                            (void) cudaGetLastError();
                            failed_n = pn;
                            piece_failed = true;
                            break;
                        }
                        committed_end += pn;
                        committed_pieces = i + 1;
                    }
                    if (piece_failed) {
                        // Return ONLY the failing and uncommitted tail pieces to the pool; keep the
                        // committed prefix [start_pieces, committed_pieces) mapped.
                        rollback_to(committed_pieces);
                        if (pool_claimed_ && vram_physical_ && vpool_bytes() > 0) {
                            const size_t dead = vpool_bytes();
                            size_t gave = 0;
                            vpool_release(dead, &gave);
                            if (!vpool_renewed_) {
                                vpool_renewed_ = true;
                                vpool_claim(gave);
                                std::fprintf(stderr,
                                             "strata-poly: --vram-physical: Windows would not map %zu MiB of the "
                                             "pool's handles for %s; %zu MiB made again\n",
                                             gave >> 20, what, vpool_bytes() >> 20);
                                continue;
                            }
                            std::fprintf(stderr,
                                         "strata-poly: --vram-physical: Windows gave no more VRAM for %s; %zu MiB of "
                                         "the pool's unmapped handles given back\n",
                                         what, gave >> 20);
                        }
                        if (&m != &arena_) rollback_to(call_start_pieces);
                        throw std::runtime_error("no VRAM for " + std::string(what) + " (" +
                                                 std::to_string(failed_n >> 20) + " MiB more)");
                    }
                }
            }

            if (short_n > 0) {
                throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(short_n >> 20) +
                                         " MiB more)");
            }
            if (!skip_zero && m.mapped > call_start_mapped) {
                zero_vram((void*) (m.base + call_start_mapped), m.mapped - call_start_mapped);
            }
            return;
        }
    }
#endif
    // With the pool a piece is one of its handles and comes from it, never from the card; a map it cannot serve
    // throws as a card that has no more VRAM does
    if (pool_on_) piece = pg_;
#ifdef STRATA_VMM_EQUAL_PIECES
    if (!pool_on_ && (m.equal || vmm_equal_pieces())) {   // whole pieces of the reservation's one size
        // an expert cache that was cut to nothing keeps its piece size for the next map (native only: under WSL
        // vmm_equal_pieces() chooses it again, as before)
        const bool keep = m.equal && !vmm_equal_pieces();
        piece = vmm_piece(m.reserved, m.pieces.empty() ? (keep ? m.piece0 : 0) : m.pieces.front().second, bytes, piece,
                          vmm_unit(grain_));
        if (keep && m.pieces.empty()) m.piece0 = piece;
        bytes = std::min(up_to(bytes, piece), m.reserved);
    } else {
        bytes = std::min(up_to(bytes, pool_on_ ? pg_ : grain_), m.reserved);
    }
#else
    bytes = std::min(up_to(bytes, pool_on_ ? pg_ : grain_), m.reserved);
#endif
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    piece = std::max(grain_, piece / grain_ * grain_);
    while (m.mapped < bytes) {
        const size_t n = std::min(bytes - m.mapped, piece);
        CUmemGenericAllocationHandle h = 0;
        // A handle of the pool when it has one.  Before fill_expert_cache() claims the pool, or in a model that has no
        // expert cache to claim it, a map with the pool empty still creates its handle, of the pool's size, and the
        // handle joins the pool when it is unmapped; once the pool is claimed an empty one means the card has no more.
        if (pool_on_ && !vpool_.empty()) {
            h = vpool_.back();
            vpool_.pop_back();
        } else if (pool_on_ && pool_claimed_) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        } else if (cuMemCreate(&h, n, &prop, 0) != CUDA_SUCCESS) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        const CUdeviceptr at = m.base + m.mapped;
        const CUresult mapped = cuMemMap(at, n, 0, h, 0);
        if (mapped != CUDA_SUCCESS) {
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
        }
        cu_ck(mapped, "mapping VRAM");
        m.pieces.emplace_back(h, n);
        m.mapped += n;
        const CUresult acc = cuMemSetAccess(at, n, &access, 1);
        if (acc != CUDA_SUCCESS) {   // HIP hands out the physical pages here, not at create: the card may not have
            cuMemUnmap(at, n);       // them even though the addresses do.  Leave m as it was and say no.
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
            m.pieces.pop_back();
            m.mapped -= n;
            (void) cudaGetLastError();   // HIP's failed SetAccess leaves a sticky error: do not let it escape with the throw
            if (pool_on_ && pool_claimed_ && vram_physical_ && !vpool_.empty()) {
                // --vram-physical (#579): Windows would not put this handle's VRAM in reach.  On the RTX 4060 Laptop the
                // claim created 4,448 MiB of handles while the process was under its DXGI budget (usage 3,250 of
                // 7,188 MiB), and once the expert cache had mapped 4,264 MiB (usage 7,512) every handle left failed
                // so (out of memory, 2), again after 500 ms.  The card had the VRAM: handles created then, as many as
                // were left (184 MiB), mapped and were written at 241 GB/s, and NVML's free figure fell from 443 to
                // 259 MiB; 600 MiB more were written at 27 GB/s (past the card, in system RAM).  So the handles left
                // are made again, once: as many as the claim sized under the card's free VRAM, no more.  Kept unmapped,
                // vpool_bytes() counted them, and a read's staging buffer cut too few experts for its map and read
                // long prompts through the narrow buffer, 18% slower.
                const size_t dead = vpool_bytes();
                size_t gave = 0;
                vpool_release(dead, &gave);
                if (!vpool_renewed_) {
                    vpool_renewed_ = true;
                    vpool_claim(gave);
                    std::fprintf(stderr, "strata-poly: --vram-physical: Windows would not map %zu MiB of the pool's "
                                         "handles for %s; %zu MiB made again\n",
                                 gave >> 20, what, vpool_bytes() >> 20);
                    continue;   // this piece again, from a handle made now
                }
                std::fprintf(stderr, "strata-poly: --vram-physical: Windows gave no more VRAM for %s; %zu MiB of the "
                                     "pool's unmapped handles given back\n",
                             what, gave >> 20);
            }
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        vmm_settle();   // on Linux ROCm the piece's pages are there once this returns, not before
        // A handle the pool kept holds what its last map left in it, expert bytes or old rows, where a created one
        // comes zeroed from the system.  Rows nothing has written yet are read by the kernels' tiles (the causal mask
        // does not stop a NaN from them), so a piece is zeroed as it is mapped.  Not the staging buffer: its uploads
        // run on another stream, and everything it holds is written before it is read.
        if (pool_on_ && &m != &stage_map_) zero_vram((void*) at, n);
    }
}

size_t Engine::wddm_shared_guard_tax_bytes() const {
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    static const bool shared_guard_off = [] {
        const char* v = std::getenv("STRATA_WDDM_SHARED_GUARD");
        return v != nullptr && v[0] == '0';
    }();
    if (shared_guard_off || vram_physical_ || !luid_valid_ || !is_hip_igpu(device_)) return 0;
    uint64_t shared_budget = 0, nonlocal_used = 0;
    std::string why;
    if (!strata::platform::gpu_shared_memory_budget(luid_, shared_budget, nonlocal_used, why)) {
        nonlocal_used = 0;
    }
    uint64_t pdh_shared = 0;
    if (!win_hip_pdh_shared_usage(luid_, pdh_shared)) pdh_shared = 0;
    WddmSharedGuardInput in{};
    in.shared_used_bytes = std::max(nonlocal_used, pdh_shared);
    in.intentional_shared_bytes = static_cast<uint64_t>(shared_slab_total_alloc());
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms) != 0) {
        in.have_os_mem = true;
        in.os_avail_phys_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
        in.os_total_phys_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
    }
    const uint64_t tax = compute_wddm_shared_guard_tax(in);
    if (tax > 0) {
        constexpr int kMaxDevices = 16;
        static std::atomic<bool> said_shared[kMaxDevices];
        if (device_ >= 0 && device_ < kMaxDevices && !said_shared[device_].exchange(true)) {
            std::fprintf(stderr,
                         "strata-poly: AMD UMA WDDM Shared guard: shared=%llu MiB (own_shared=%llu MiB), "
                         "os_avail=%llu/%llu MiB -> withholding +%llu MiB (STRATA_WDDM_SHARED_GUARD=0: off)\n",
                         (unsigned long long) (in.shared_used_bytes >> 20),
                         (unsigned long long) (in.intentional_shared_bytes >> 20),
                         (unsigned long long) (in.have_os_mem ? (in.os_avail_phys_bytes >> 20) : 0),
                         (unsigned long long) (in.have_os_mem ? (in.os_total_phys_bytes >> 20) : 0),
                         (unsigned long long) (tax >> 20));
        }
    }
    return static_cast<size_t>(std::min<uint64_t>(tax, static_cast<uint64_t>(SIZE_MAX)));
#else
    return 0;
#endif
}

size_t Engine::linux_hip_uma_clamp_free(size_t free_b, bool log) const {
#if defined(__linux__) && defined(STRATA_USE_HIP)
    if (is_hip_igpu(device_) && opt_.vram_reserve_mib < 0) {
        const size_t ram = ram_available();
        if (ram > 0) {
            const uint64_t carveout_free = linux_hip_carveout_free_bytes(device_);
            const size_t safe_uma = static_cast<size_t>(compute_linux_hip_uma_free_cap(
                static_cast<uint64_t>(free_b), static_cast<uint64_t>(ram), carveout_free));
            if (safe_uma < free_b) {
                if (log) {
                    const size_t os_headroom = std::min<size_t>(size_t(3) << 30, ram / 8);
                    std::fprintf(stderr,
                                 "strata-poly: AMD iGPU UMA: clamping expert-cache free budget %.2f -> %.2f GiB "
                                 "(MemAvailable %.2f GiB, %.2f GiB OS headroom, %.2f GiB carveout free)\n",
                                 (double) free_b / double(1ull << 30), (double) safe_uma / double(1ull << 30),
                                 (double) ram / double(1ull << 30), (double) os_headroom / double(1ull << 30),
                                 (double) carveout_free / double(1ull << 30));
                }
                return safe_uma;
            }
        }
    }
#else
    (void) log;
#endif
    return free_b;
}

size_t Engine::cuda_uma_clamp_free(size_t free_b, size_t total_b) const {
#if defined(__linux__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (!vram_physical_ && cuda_detail::cuda_uma_drop_mode() != 0 && cuda_detail::is_cuda_uma(device_)) {
        return cuda_detail::cuda_uma_effective_free_bytes(
            free_b, total_b, strata::core::available_host_bytes(), true);
    }
#else
    (void) total_b;
#endif
    return free_b;
}

#if defined(__linux__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
// On Linux UMA GPUs (AMD iGPU or Linux CUDA UMA), release OS page-cache duplicates of tensors already uploaded
// into VRAM/GTT. Only touches exact uploaded byte ranges (never touches tok_embd_, PLE tables, or cold uncached CPU experts).
void Engine::drop_uma_uploaded_pages(bool include_cached_experts) {
#if defined(STRATA_USE_HIP)
    const int mode = hip_uma_drop_mode();
    const bool active = is_hip_igpu(device_) && mode != 0 && !opt_.lock_experts;
    const char* const label = "AMD iGPU UMA";
#else
    const int mode = cuda_detail::cuda_uma_drop_mode();
    const bool active = cuda_detail::is_cuda_uma(device_) && mode != 0 && !opt_.lock_experts;
    const char* const label = "CUDA UMA";
#endif
    if (!active) {
        uma_uploaded_.clear();
        return;
    }
#if defined(STRATA_USE_HIP)
    const size_t avail = ram_available();
    const bool evict_cache = (mode == 2) || (avail > 0 && avail < (size_t(16) << 30));
#else
    const bool evict_cache = true;
    const uintptr_t tok_lo = reinterpret_cast<uintptr_t>(tok_embd_);
    const size_t tok_bytes = (tok_embd_ && n_vocab_ > 0 && tok_row_ > 0)
                                 ? static_cast<size_t>(n_vocab_) * tok_row_
                                 : size_t(0);
    const uintptr_t tok_hi = tok_bytes > 0 ? (tok_lo + tok_bytes) : uintptr_t(0);
#endif
    std::vector<std::pair<const uint8_t*, size_t>> spans;
    spans.swap(uma_uploaded_);
    if (include_cached_experts) {
        for (const Layer& L : layers_) {
            if (!L.moe_cache || L.exp_owned_mem) continue;
            for (int e = 0; e < n_expert_; ++e) {
                if (!L.slot[(size_t) e]) continue;
                if (L.exp_gate && L.gu_bytes) spans.emplace_back(L.exp_gate + (size_t) e * L.gu_stride, L.gu_bytes);
                if (L.exp_up && L.u_bytes) spans.emplace_back(L.exp_up + (size_t) e * L.u_stride, L.u_bytes);
                if (L.exp_down && L.d_bytes) spans.emplace_back(L.exp_down + (size_t) e * L.d_bytes, L.d_bytes);
            }
        }
    }
    if (spans.empty()) return;
    sync_st("uma drop");
    size_t dropped_bytes = 0;
    const size_t page = (size_t) std::max<long>(sysconf(_SC_PAGESIZE), 4096L);
    for (const Shards* sh : {gg_.get(), dg_.get()}) {
        if (!sh) continue;
        const auto views = sh->views();
        const auto& paths = sh->paths();
        for (size_t vi = 0; vi < views.size(); ++vi) {
            const uint8_t* base = (const uint8_t*) views[vi].first;
            const size_t vlen = views[vi].second;
            if (!base || vlen == 0) continue;
#if defined(STRATA_USE_HIP)
            std::vector<std::pair<size_t, size_t>> ivs;
            for (const auto& sp : spans) {
                if (sp.first >= base && sp.first + sp.second <= base + vlen) {
                    const size_t a = (((size_t) (sp.first - base)) + page - 1) / page * page;
                    const size_t b = ((size_t) (sp.first - base) + sp.second) / page * page;
                    if (b > a) ivs.emplace_back(a, b);
                }
            }
            if (ivs.empty()) continue;
            std::sort(ivs.begin(), ivs.end());
            std::vector<std::pair<size_t, size_t>> aligned;
            for (const auto& iv : ivs) {
                if (!aligned.empty() && iv.first <= aligned.back().second) {
                    aligned.back().second = std::max(aligned.back().second, iv.second);
                } else {
                    aligned.push_back(iv);
                }
            }
#else
            std::vector<std::pair<size_t, size_t>> raw_ivs;
            for (const auto& sp : spans) {
                if (sp.first >= base && sp.first <= base + vlen &&
                    sp.second <= static_cast<size_t>((base + vlen) - sp.first)) {
                    const size_t raw_a = static_cast<size_t>(sp.first - base);
                    const size_t raw_b = raw_a + sp.second;
                    if (raw_b > raw_a) raw_ivs.emplace_back(raw_a, raw_b);
                }
            }
            std::vector<std::pair<size_t, size_t>> protected_ivs;
            if (tok_hi > tok_lo) {
                const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
                const uintptr_t view_end = base_addr + vlen;
                if (tok_lo < view_end && tok_hi > base_addr) {
                    const size_t p_lo = tok_lo > base_addr ? static_cast<size_t>(tok_lo - base_addr) : size_t(0);
                    const size_t p_hi = tok_hi < view_end ? static_cast<size_t>(tok_hi - base_addr) : vlen;
                    if (p_hi > p_lo) protected_ivs.emplace_back(p_lo, p_hi);
                }
            }
            const auto aligned = poly::merge_and_page_align_inward(
                std::move(raw_ivs), page, std::move(protected_ivs));
            if (aligned.empty()) continue;
#endif
            const int fd = (evict_cache && vi < paths.size()) ? ::open(paths[vi].c_str(), O_RDONLY | O_CLOEXEC) : -1;
            for (const auto& iv : aligned) {
                const size_t len = iv.second - iv.first;
                (void) madvise((void*) (base + iv.first), len, MADV_DONTNEED);
                if (fd >= 0) (void) posix_fadvise(fd, (off_t) iv.first, (off_t) len, POSIX_FADV_DONTNEED);
                dropped_bytes += len;
            }
            if (fd >= 0) ::close(fd);
        }
    }
    if (evict_cache && dropped_bytes >= (size_t(64) << 20)) {
        std::fprintf(stderr, "strata-poly: %s: evicted %.2f GiB of duplicate GGUF page cache\n",
                     label, (double) dropped_bytes / double(1ull << 30));
    }
}
#endif

size_t Engine::hip_uma_guard_free_bytes(size_t free_b, bool log) const {
    const size_t shared_tax = wddm_shared_guard_tax_bytes();
    free_b = free_b > shared_tax ? free_b - shared_tax : 0;
    return linux_hip_uma_clamp_free(free_b, log);
}

size_t Engine::wddm_clamp_free_bytes(size_t free_b) const {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    if (!pool_on_ && !vram_physical_ && luid_valid_) {
        uint64_t dxgi_b = 0, dxgi_u = 0;
        std::string why;
        if (strata::platform::gpu_local_memory_budget(luid_, dxgi_b, dxgi_u, why) && dxgi_b > 0) {
            if (!opt_.disable_wddm_cliff_cap && wddm_cliff_cap_ > 0 &&
                !should_clear_wddm_cliff_cap(true, dxgi_b, wddm_cliff_cap_, wddm_cliff_peak_b_)) {
                dxgi_b = std::min<uint64_t>(dxgi_b, wddm_cliff_cap_);
            }
            const size_t dxgi_free =
                dxgi_b > dxgi_u ? (size_t) std::min<uint64_t>(dxgi_b - dxgi_u, (uint64_t) SIZE_MAX) : 0;
            free_b = std::min(free_b, dxgi_free);
        }
    }
#elif defined(_WIN32) && defined(STRATA_USE_HIP)
    const size_t shared_tax = wddm_shared_guard_tax_bytes();
    free_b = free_b > shared_tax ? free_b - shared_tax : 0;
#endif
    return free_b;
}

// Piecewise Windows WDDM VMM mapping with immediate VidMm commit + cliff backoff.
// Under Windows WDDM with shared GPU contention (desktop/other CUDA processes), DXGI CurrentBudget stays flat
// until total GPU usage crosses a fair-share threshold, then abruptly collapses (e.g. 7,131 -> 3,688 MiB,
// cuda_free -> 0) once the mapped pages are touched. Mapping one piece at a time, zeroing it synchronously,
// and rolling back if budget snaps down stops before the paging cliff and learns `wddm_cliff_cap_`.
size_t Engine::vmm_map_wddm_guarded(Mapped& m, size_t target_bytes, size_t piece, size_t margin_bytes,
                                    const char* what, bool zero_pieces, size_t cliff_margin_bytes) {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
    const size_t start_mapped = m.mapped;
    const size_t aligned_target = std::min(up_to(target_bytes, grain_), m.reserved);
    if (aligned_target <= start_mapped) return 0;
    const size_t cliff_margin =
        cliff_margin_bytes > 0 ? std::min(margin_bytes, cliff_margin_bytes) : margin_bytes;
    uint64_t peak_dxgi_b = 0;
    {
        uint64_t b0 = 0, u0 = 0;
        std::string why;
        if (strata::platform::gpu_local_memory_budget(luid_, b0, u0, why)) peak_dxgi_b = b0;
    }
    const size_t step_unit = std::max(grain_, piece / grain_ * grain_);
    constexpr uint64_t kCliffDropBytes = uint64_t(256) << 20;
    while (m.mapped < aligned_target) {
        const size_t n = std::min(aligned_target - m.mapped, step_unit);
        if (n == 0) break;
        uint64_t dxgi_b = 0, dxgi_u = 0;
        std::string why;
        const bool dxgi_ok = strata::platform::gpu_local_memory_budget(luid_, dxgi_b, dxgi_u, why) && dxgi_b > 0;
        size_t cf = 0, ct = 0;
        if (cudaMemGetInfo(&cf, &ct) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        if (dxgi_ok) {
            peak_dxgi_b = std::max(peak_dxgi_b, dxgi_b);
            const uint64_t raw_room = dxgi_b > dxgi_u ? dxgi_b - dxgi_u : 0;
            if (std::min<uint64_t>(cf, raw_room) < (uint64_t) n + (uint64_t) margin_bytes) break;
            if (!opt_.disable_wddm_cliff_cap && wddm_cliff_cap_ > 0 &&
                should_clear_wddm_cliff_cap(true, dxgi_b, wddm_cliff_cap_, wddm_cliff_peak_b_)) {
                wddm_cliff_cap_ = 0;
                wddm_cliff_peak_b_ = 0;
            }
            if (!opt_.disable_wddm_cliff_cap && wddm_cliff_cap_ > 0) {
                const uint64_t cap_room = wddm_cliff_cap_ > dxgi_u ? wddm_cliff_cap_ - dxgi_u : 0;
                if (cap_room < (uint64_t) n + (uint64_t) cliff_margin) break;
            }
        } else if (cf < n + margin_bytes) {
            break;
        }

        const size_t before = m.mapped;
        try {
            vmm_map(m, before + n, step_unit, what);
        } catch (const std::runtime_error&) {
            break;
        }
        if (m.mapped <= before) break;
        const size_t added = m.mapped - before;
        if (zero_pieces) {
            zero_vram((uint8_t*) m.base + before, added);
        } else {
            ck(cudaMemsetAsync((uint8_t*) m.base + before, 0, added, cs(st_)), what);
        }
        sync_st(what);

        uint64_t dxgi_b2 = 0, dxgi_u2 = 0;
        const bool dxgi_ok2 = strata::platform::gpu_local_memory_budget(luid_, dxgi_b2, dxgi_u2, why) && dxgi_b2 > 0;
        size_t cf2 = 0, ct2 = 0;
        if (cudaMemGetInfo(&cf2, &ct2) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        WddmCliffStepInput step_in{};
        step_in.dxgi_ok = dxgi_ok2;
        step_in.peak_dxgi_budget = peak_dxgi_b;
        step_in.dxgi_budget = dxgi_b2;
        step_in.dxgi_usage = dxgi_u2;
        step_in.cuda_free = cf2;
        step_in.margin_bytes = margin_bytes;
        step_in.cliff_drop_bytes = kCliffDropBytes;
        const WddmCliffStepDecision step_dec = evaluate_wddm_cliff_step(step_in);
        peak_dxgi_b = step_dec.next_peak_dxgi_budget;
        const bool budget_collapsed = step_dec.budget_collapsed;
        const bool over_margin = step_dec.over_margin;
        if (!budget_collapsed && !over_margin) continue;

        const uint64_t cliff_u = dxgi_u2;
        const uint64_t collapsed_b = dxgi_b2;
        bool cliff_recovered = false;
        const size_t target_cap_margin = budget_collapsed ? cliff_margin : margin_bytes;
        while (m.mapped > start_mapped && !m.pieces.empty()) {
            const size_t before_unmap = m.mapped;
            const size_t last_n = m.pieces.back().second;
            const size_t next_mapped = m.mapped > last_n ? m.mapped - last_n : 0;
            vmm_unmap(m, std::max(start_mapped, next_mapped));
            if (m.mapped >= before_unmap) break;
            sync_st(what);

            uint64_t bn = 0, un = 0;
            const bool ok_n = strata::platform::gpu_local_memory_budget(luid_, bn, un, why) && bn > 0;
            size_t cfn = 0, ctn = 0;
            if (cudaMemGetInfo(&cfn, &ctn) != cudaSuccess) {
                (void) cudaGetLastError();
                break;
            }
            WddmCliffRollbackInput rb_in{};
            rb_in.dxgi_ok = ok_n;
            rb_in.budget_collapsed = budget_collapsed;
            rb_in.cliff_recovered = cliff_recovered;
            rb_in.peak_dxgi_budget = peak_dxgi_b;
            rb_in.dxgi_budget = bn;
            rb_in.dxgi_usage = un;
            rb_in.cuda_free = cfn;
            rb_in.margin_bytes = margin_bytes;
            rb_in.target_cap_margin = target_cap_margin;
            rb_in.current_cliff_cap = opt_.disable_wddm_cliff_cap ? 0 : wddm_cliff_cap_;
            rb_in.cliff_drop_bytes = kCliffDropBytes;
            const WddmCliffRollbackDecision rb = evaluate_wddm_cliff_rollback(rb_in);
            cliff_recovered = rb.cliff_recovered;
            if (!opt_.disable_wddm_cliff_cap && rb.learned_cliff_cap) {
                record_wddm_cliff_cap(wddm_cliff_cap_, wddm_cliff_peak_b_, rb.next_cliff_cap, peak_dxgi_b);
            }
            if (rb.should_stop) {
                break;
            }
        }
        if (budget_collapsed) {
            const int64_t cliff_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            wddm_hyst_.note_shrink(cliff_ms);
            const size_t applied_margin = cliff_recovered ? target_cap_margin : margin_bytes;
            std::fprintf(stderr,
                         "strata-poly: WDDM VRAM cliff at %llu MiB (budget %llu -> %llu MiB); "
                         "cap=%llu MiB, arena=%zu MiB (margin=%zu MiB)\n",
                         (unsigned long long) (cliff_u >> 20), (unsigned long long) (peak_dxgi_b >> 20),
                         (unsigned long long) (collapsed_b >> 20), (unsigned long long) (wddm_cliff_cap_ >> 20),
                         m.mapped >> 20, applied_margin >> 20);
        }
        break;
    }
    return m.mapped > start_mapped ? m.mapped - start_mapped : 0;
#else
    (void) margin_bytes;
    (void) zero_pieces;
    (void) cliff_margin_bytes;
    const size_t start_mapped = m.mapped;
    vmm_map(m, target_bytes, piece, what);
    return m.mapped > start_mapped ? m.mapped - start_mapped : 0;
#endif
}

#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
// WSL2 (the card through /dev/dxg, no /dev/kfd: librocdxg) gives a released piece's VRAM back at the release, with its
// addresses still reserved: a 64 MiB handle unmapped and released came back whole within 100 ms (an RX 9060 XT and an
// RX 9070 XT class card under WSL2, ROCm 7.2.4).  So there the kept pieces are not unmapped and mapped again (below):
// that cycle was the 4.2 s hipMemUnmap at an 8K prompt's first read.  STRATA_VMM_READDRESS=1 keeps the cycle there too;
// =0 skips it on any Linux HIP build (a test switch: on native amdgpu the released VRAM then stays the process's, and
// the engine says so).  A release whose VRAM does not come back within the wait turns the cycle on from then on.
static bool& vmm_release_frees() {
    static bool on = [] {
        if (const char* v = std::getenv("STRATA_VMM_READDRESS"); v && v[0]) {
            if (v[0] == '0' && !vmm_under_dxg())
                std::fprintf(stderr, "strata-poly: STRATA_VMM_READDRESS=0 outside WSL2: VRAM given back stays this "
                                     "process's until it ends\n");
            return v[0] == '0';
        }
        return vmm_under_dxg();
    }();
    return on;
}
#endif

// Gives back the pieces of m that lie past its first `bytes`.  The card must be done with them.
void Engine::vmm_unmap(Mapped& m, size_t bytes) {
    const size_t had = m.mapped;
    struct PublishVramCapGuard {
        const Engine* self;
        const Mapped& mapped;
        size_t before;
        ~PublishVramCapGuard() {
            if (!self->pool_on_ && mapped.mapped != before) self->publish_vram_cap();
        }
    } vram_cap_guard{this, m, had};
#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
    size_t free0 = 0;
    if (!pool_on_ && vmm_release_frees() && m.mapped > bytes) {
        size_t t = 0;
        (void) cudaMemGetInfo(&free0, &t);
    }
#endif
    while (!m.pieces.empty() && m.mapped - m.pieces.back().second >= bytes) {
        const auto [h, n] = m.pieces.back();
        m.mapped -= n;
        m.pieces.pop_back();
        cu_ck(cuMemUnmap(m.base + m.mapped, n), "unmapping VRAM");
        if (pool_on_) vpool_push_handle(h, n);   // kept: the next map of any region takes it
        else cu_ck(cuMemRelease(h), "unmapping VRAM");
    }
    if (pool_on_) return;   // nothing went back to the card, so there are no addresses to free for it either
#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
    // On ROCm the released pieces stay the process's while their addresses are reserved (an RX 9070 XT: 320 MiB
    // unmapped and released, 32 MiB more free; the addresses freed, all of it).  The kept pieces leave their
    // addresses, which are freed and reserved again where they were, and come back with their bytes.  Once the first
    // has left, the slots, the recorded launches and m point at VRAM that is not there: a step that fails from
    // there on ends the engine (the server starts it again for the next request) rather than reading that VRAM.
    if (m.mapped == had || !m.base) return;
    // WSL2 (vmm_release_frees()): the VRAM is back already, counted a moment later (as below, 100 ms at most), and the
    // kept pieces stay where they are.  Not for a map given back whole (m.pieces empty): a read's rows are mapped again
    // with another piece size, which librocdxg refuses after a larger one in the same reservation (vmm_map()), so that
    // one still gets fresh addresses - there is nothing kept to map again, so the cycle costs nothing there.
    if (vmm_release_frees() && !m.pieces.empty()) {
        const size_t want = free0 + (had - m.mapped) / 8 * 7;
        size_t f = 0, t = 0;
        for (int i = 0; i < 100 && f < want; ++i) {
            (void) cudaMemGetInfo(&f, &t);
            if (f < want) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (f >= want) return;
        vmm_release_frees() = false;   // this driver kept it: the cycle from now on, this time included
        std::fprintf(stderr, "strata-poly: the VRAM given back did not come back without its addresses (%zu of %zu MiB "
                             "within 100 ms): mapping the kept VRAM again from now on\n",
                     f > free0 ? (f - free0) >> 20 : 0, (had - m.mapped) >> 20);
    }
    // The cycle (native amdgpu): below.
    const auto must = [](CUresult r, const char* what) {
        if (r == CUDA_SUCCESS) return;
        const char* s = nullptr;
        (void) cuGetErrorString(r, &s);
        std::fprintf(stderr, "strata-poly: %s while giving VRAM back: %s; the caches are no longer mapped, so the "
                             "engine stops\n", what, s ? s : "unknown error");
        std::abort();
    };
    for (size_t at = m.mapped, i = m.pieces.size(); i > 0; --i) {
        at -= m.pieces[i - 1].second;
        must(cuMemUnmap(m.base + at, m.pieces[i - 1].second), "unmapping the kept VRAM");
    }
    size_t free_b = 0, total_b = 0;
    (void) cudaMemGetInfo(&free_b, &total_b);
    const CUdeviceptr was = m.base;
    must(cuMemAddressFree(m.base, m.reserved), "freeing the addresses");
    CUdeviceptr p = 0;
    must(cuMemAddressReserve(&p, m.reserved, 0, was, 0), "reserving the addresses again");
    if (p != was) {   // the slots and the recorded launches point into the old addresses
        std::fprintf(stderr, "strata-poly: the VRAM addresses could not be reserved again where they were, so the "
                             "engine stops\n");
        std::abort();
    }
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device_;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t at = 0;
    for (const auto& [h, n] : m.pieces) {
        must(cuMemMap(m.base + at, n, 0, h, 0), "mapping VRAM again");
        must(cuMemSetAccess(m.base + at, n, &access, 1), "mapping VRAM again");
        at += n;
    }
    vmm_settle();   // the slots and the recorded launches point into these pieces: nothing may run before they are back
    // amdgpu counts the VRAM as free 2 to 5 ms later: a reading before that (mind_vram()'s log line, cover()) is
    // short by what was given back.  At most 100 ms, as another program may take VRAM meanwhile.
    const size_t back = (had - m.mapped) / 8 * 7, want = free_b + back;
    for (int i = 0; i < 100 && free_b < want; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        (void) cudaMemGetInfo(&free_b, &total_b);
    }
#else
    (void) had;
#endif
}

// For the destructor: what is left of m, and its addresses, without throwing.
void Engine::vmm_free(Mapped& m) {
    for (; !m.pieces.empty(); m.pieces.pop_back()) {
        m.mapped -= m.pieces.back().second;
        cuMemUnmap(m.base + m.mapped, m.pieces.back().second);
        cuMemRelease(m.pieces.back().first);
    }
    if (m.base) cuMemAddressFree(m.base, m.reserved);
    m.base = 0;
}

#if !defined(STRATA_GPU_METAL)
Mmq::Work Engine::compute_mmq_work_need() const {
    Mmq::Work need;
    const auto take = [&](uint32_t type, int64_t w_rows, int64_t w_cols, int64_t rows, bool by_ids, int64_t ld) {
        const Mmq::Work w = Mmq::work((int) type, w_rows, w_cols, rows, by_ids, ld);
        need.floats = std::max(need.floats, w.floats);
        need.halves = std::max(need.halves, w.halves);
    };
    for (const Layer& L : layers_) {
        if (!L.mmq) continue;
        if (L.mixed()) {
            take(L.gu_type, n_ff_exp_, n_embd_, (int64_t) mmq_work_rr_, true, 2 * n_ff_exp_);
            take(L.u_type, n_ff_exp_, n_embd_, (int64_t) mmq_work_rr_, true, 2 * n_ff_exp_);
        } else {
            take(L.gu_type, 2 * n_ff_exp_, n_embd_, (int64_t) mmq_work_rr_, true, 2 * n_ff_exp_);
        }
        take(L.d_type, n_embd_, n_ff_exp_, (int64_t) mmq_work_rr_, true, n_embd_);
    }
    for (const Dev& d : mats_) {
        if (d.n_in <= prompt_q_max_ && (d.p != output_.p || mmq_work_wide_steps_)) {
            const int work_rows = (d.p == output_.p) ? mmq_work_output_rows_ : rows_;
            take(d.type, d.n_out, d.n_in, work_rows, false, d.n_out);
        }
    }
    return need;
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
void Engine::reconcile_settled_cuda_mmq() {
    // Sole call site in Engine::load() runs after settled CUDA tier defaults and before
    // take_prompt(rows_) / build_mirror(), so work_map_ is always an unmapped VMM reservation.
    // Guard strictly on work_map_.mapped == 0 so prompt_cut_ and DXGI accounting cannot be touched.
    if (!prompt_lends_ || !work_map_.base || work_bytes_ == 0 || work_map_.mapped != 0 || !mmq_) return;
    const Mmq::Work settled_need = compute_mmq_work_need();
    const size_t work_grain = (pool_on_ && pg_ > grain_) ? pg_ : grain_;
    const SettledMmqWorkPlan plan =
        plan_settled_mmq_work_reconcile(work_bytes_, settled_need.floats, settled_need.halves, work_grain);
    if (!plan.release_all && !plan.shrink_reserve) return;
    const size_t old_bytes = work_bytes_;
    vmm_free(work_map_);
    work_map_.reserved = 0;
    work_over_ = 0;
    mmq_->give(nullptr, 0, nullptr, 0, blas_);
    work_bytes_ = 0;
    work_lent_ = false;
    if (plan.shrink_reserve) {
        vmm_reserve(work_map_, plan.aligned_work_bytes);
        work_bytes_ = plan.aligned_work_bytes;
        work_lent_ = true;
        uint8_t* w = (uint8_t*) work_map_.base;
        mmq_->give(settled_need.floats ? (float*) w : nullptr, settled_need.floats,
                   settled_need.halves ? w + plan.floats_bytes : nullptr, settled_need.halves, blas_);
    }
    std::fprintf(stderr, "strata-poly: settled CUDA tier reconciled MMQ work reservation %.1f -> %.1f MiB\n",
                 (double) old_bytes / 1048576.0, (double) work_bytes_ / 1048576.0);
}
#endif

// read_groups()'s rows: `bytes` of VRAM at carry_map_ (addresses for `most`), out of the expert cache where the card
// has not that much free, until end_read() gives it back (carry_give()).  Null where it cannot be mapped.
float* Engine::carry_take(size_t bytes, size_t most) {
    if (!carry_map_.base) vmm_reserve(carry_map_, most);
    if (bytes > carry_map_.reserved) return nullptr;
    if (carry_map_.mapped >= bytes) return (float*) carry_map_.base;
    finish_async_loan_return(true);
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "a read's rows");
    sync_st("a read's rows");
    const size_t want = up_to(bytes, pool_on_ ? pg_ : grain_) - carry_map_.mapped;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    free_b = wddm_clamp_free_bytes(free_b);
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    free_b = cuda_uma_clamp_free(free_b, total_b);
    free_b = linux_hip_uma_clamp_free(free_b, false);
    if (pool_on_) free_b = vpool_bytes();
    else free_b = vram_cap_free_bytes(free_b, device_);
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
    if (exp_ && free_b < want + quarter) {
        const size_t had = expert_cache_bytes();
        shrink_cache(want + quarter - free_b);
        held_is_budget();
        const size_t now = expert_cache_bytes();
        carry_cut_ += had > now ? had - now : 0;
    }
    if (!vram_cap_allows_vmm_add(want)) {
        carry_give();
        return nullptr;
    }
    const size_t prev_carry = carry_map_.mapped;
    carry_lent_ = true;   // carry_give() gives back what was cut even if the map below fails
    try {
        vmm_map(carry_map_, bytes, SIZE_MAX, "a read's rows");
    } catch (const std::runtime_error&) {
        carry_give();
        return nullptr;
    }
    if ((!pool_on_ || !pool_claimed_) && carry_map_.mapped > prev_carry)
        dxgi_reclaim_.note_alloc(carry_map_.mapped - prev_carry);
    return (float*) carry_map_.base;
}

bool Engine::lend_map(Mapped& m, size_t bytes, size_t most, const char* what) {
#if defined(STRATA_GPU_METAL)
    (void) m, (void) bytes, (void) most, (void) what;
    return false;
#else
    if (!vmm_ || split_ || bytes == 0) return false;
    if (!m.base) vmm_reserve(m, std::max(bytes, most));
    if (bytes > m.reserved) return false;
    if (m.mapped >= bytes) return true;
    finish_async_loan_return(true);
    if (up_) ck(cudaStreamSynchronize(cs(up_)), what);
    sync_st(what);
    const size_t want = up_to(bytes, pool_on_ ? pg_ : grain_) - m.mapped;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    free_b = wddm_clamp_free_bytes(free_b);
    free_b = cuda_uma_clamp_free(free_b, total_b);
    free_b = linux_hip_uma_clamp_free(free_b, false);
    if (pool_on_) free_b = vpool_bytes();
    else free_b = vram_cap_free_bytes(free_b, device_);
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
    if (exp_ && free_b < want + quarter) {
        const size_t had = expert_cache_bytes();
        shrink_cache(want + quarter - free_b);
        held_is_budget();
        const size_t now = expert_cache_bytes();
        lend_cut_ += had > now ? had - now : 0;
    }
    if (!vram_cap_allows_vmm_add(want)) return false;
    if (std::find(lent_maps_.begin(), lent_maps_.end(), &m) == lent_maps_.end()) lent_maps_.push_back(&m);
    try {
        vmm_map(m, bytes, SIZE_MAX, what);
    } catch (const std::runtime_error&) {
        return false;   // what was cut goes back at end_read()
    }
    return true;
#endif
}

void Engine::lend_give() {
#if !defined(STRATA_GPU_METAL)
    on_lend_give();
    if (lent_maps_.empty() && lend_cut_ == 0) return;
    if (!lent_maps_.empty()) {
        finish_async_loan_return(true);
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "a read's lent buffers");
        if (rs_) ck(cudaStreamSynchronize(cs(rs_)), "a read's lent buffers");
        if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "a read's lent buffers");
        sync_st("a read's lent buffers");
        for (Mapped* m : lent_maps_) vmm_unmap(*m, 0);
        lent_maps_.clear();
    }
    if ((exp_ || slab_experts_enabled()) && lend_cut_ > 0) {
        const size_t grow = std::min(lend_cut_, reclaimable_cache_headroom());
        if (grow > 0) {
            const size_t before_grow = expert_cache_bytes();
            grow_cache(grow, true);
            const size_t after_grow = expert_cache_bytes();
            if (after_grow > before_grow) {
                if (!pool_on_ || !pool_claimed_) dxgi_reclaim_.note_alloc(after_grow - before_grow);
                invalidate_midgen_vram_poll_cache();
            }
        } else {
            held_is_budget();
        }
        lend_cut_ -= grow;
        if (lend_cut_ > 0) reset_vram_poll_state();
    } else {
        lend_cut_ = 0;
    }
#endif
}

void Engine::carry_give() {
    finish_async_loan_return(true);
    if (!carry_lent_ && carry_cut_ == 0) return;
    if (carry_lent_) {
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "a read's rows");
        if (rs_) ck(cudaStreamSynchronize(cs(rs_)), "a read's rows");
        if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "a read's rows");
        sync_st("a read's rows");
        vmm_unmap(carry_map_, 0);
        carry_lent_ = false;
    }
    if ((exp_ || slab_experts_enabled()) && carry_cut_ > 0) {
        const size_t grow = std::min(carry_cut_, reclaimable_cache_headroom());
        if (grow > 0) {
            const size_t before_grow = expert_cache_bytes();
            grow_cache(grow, true);
            const size_t after_grow = expert_cache_bytes();
            if (after_grow > before_grow) {
                if (!pool_on_ || !pool_claimed_) dxgi_reclaim_.note_alloc(after_grow - before_grow);
                invalidate_midgen_vram_poll_cache();
            }
        } else held_is_budget();
        carry_cut_ -= grow;
        if (carry_cut_ > 0) reset_vram_poll_state();
    } else {
        carry_cut_ = 0;
    }
}

int Engine::slab_grow_to(size_t target_bytes) {
    if (freeze_experts_) return 0;
    const bool was_all_cached = all_cached();
    settle_swaps();
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "slab grow");
    sync_st("slab grow");
    if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "slab grow");
    for (Ahead& g : ahead_) g.il = -1;

    struct Cand {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<Cand> cands;
    size_t missing_bytes = 0;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + (size_t) e;
            if (L.slot[(size_t) e] || (!coming_.empty() && coming_[i])) continue;
            const double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            cands.push_back({il, e, L.slot_bytes, used / (double) L.slot_bytes});
            missing_bytes += L.slot_bytes;
        }
    }
    if (cands.empty()) return 0;
    const size_t cur_cap = slab_total_cap();
    const size_t budget_add = target_bytes > cur_cap ? target_bytes - cur_cap : 0;
    const size_t want_add = std::min(missing_bytes, budget_add);
    if (want_add < slot_max_) return 0;

    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });
    std::vector<Cand> taken;
    size_t room = want_add;
    for (const Cand& c : cands) {
        if (c.bytes > room) continue;
        room -= c.bytes;
        taken.push_back(c);
    }
    if (taken.empty()) return 0;
    std::sort(taken.begin(), taken.end(),
              [](const Cand& a, const Cand& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });

    // Partition `taken` into <=512 MiB slabs so every expert fits completely inside one slab
    // while halving WDDM hipFree count on full shrink (~0.29s for 20.5 GiB).
    constexpr size_t kSlabBytes = 512ULL << 20;
    std::vector<ExpertUploadItem> uploads;
    uploads.reserve(taken.size());
    size_t i = 0;
    while (i < taken.size()) {
        size_t chunk_bytes = 0;
        size_t j = i;
        while (j < taken.size() && (chunk_bytes == 0 || chunk_bytes + taken[j].bytes <= kSlabBytes)) {
            chunk_bytes += taken[j].bytes;
            ++j;
        }
        const size_t alloc_bytes = chunk_bytes + 256;
        uint8_t* ptr = nullptr;
        if (cudaMalloc((void**) &ptr, alloc_bytes) != cudaSuccess || ptr == nullptr) {
            (void) cudaGetLastError();
            break;
        }
        zero_vram(ptr + chunk_bytes, 256);
        ExpSlab slab{};
        slab.ptr = ptr;
        slab.cap = chunk_bytes;
        slab.alloc = alloc_bytes;
        slab.used = chunk_bytes;
        size_t off = 0;
        for (size_t k = i; k < j; ++k) {
            const Cand& c = taken[k];
            uint8_t* dst = ptr + off;
            off += c.bytes;
            uploads.push_back({c.il, c.e, dst, c.bytes});
        }
        exp_slabs_.push_back(slab);
        i = j;
    }
    if (uploads.empty()) return 0;
    upload_experts_batched(uploads, true);
    for (const ExpertUploadItem& u : uploads) {
        layers_[(size_t) u.il].slot[(size_t) u.e] = u.dst;
        invalidate_trim_dropped(u.il, u.e);
        ++cached_;
    }
    mark_slots_dirty();
    exp_ = exp_slabs_.empty() ? nullptr : exp_slabs_.front().ptr;
    exp_at_ = slab_total_used() + shared_slab_total_used();
    staged_il_ = -1;
    ring_il_ = -1;
    drop_ring_next();
    recompute_outside_bytes();
    refresh_stage_uncached();
    if (was_all_cached != all_cached()) invalidate_card_moe_graphs();
    return (int) uploads.size();
}

bool Engine::cuda_bmtp_r64_active() const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    return poly::cuda_bmtp_r64_enabled() && cuda_step_r64_active();
#else
    return false;
#endif
}

int Engine::bmtp_step_row_cap() const {
    int cap = poly::compute_bmtp_step_cap(step_rows_alone(), cuda_bmtp_r64_active(), cuda_step_rmax_limit());
    if (!next_ && wlogits_rows_ > 0) cap = std::min(cap, wlogits_rows_);
    if (step_h_ && step_h_rows_ > 0) cap = std::min(cap, step_h_rows_);
    if (h_at_stride_ >= 2) cap = std::min(cap, (int) (h_at_stride_ / 2));
    return cap;
}

int Engine::bmtp_draft_budget(int active_seqs) const {
    const int step_cap = bmtp_step_row_cap();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::resolve_cuda_batch_mtp_draft_budget(
        active_seqs, step_cap, opt_.batch_mtp_max_seqs, opt_.batch_mtp_max_seqs_explicit,
        cuda_batch_mtp_alloc_capped_);
#else
    return std::max(0, step_cap - active_seqs);
#endif
}

}  // namespace strata::poly
