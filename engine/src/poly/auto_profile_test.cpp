// src/poly/auto_profile_test.cpp - Standalone host unit tests for `strata-poly --auto-profile`.
#include "auto_profile.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

constexpr uint64_t kGiB = uint64_t(1) << 30;

strata::poly::ModelProbeResult make_probe(const std::string& arch, const std::string& backend,
                                          uint64_t dense_bytes, uint64_t expert_bytes, uint64_t ple_bytes,
                                          uint64_t kv_f16 = 24576, int64_t n_ctx = 262144) {
    strata::poly::ModelProbeResult r;
    r.valid_gguf = true;
    r.supported = true;
    r.arch = arch;
    r.backend = backend;
    r.dense_bytes = dense_bytes;
    r.expert_bytes = expert_bytes;
    r.ple_bytes = ple_bytes;
    r.total_file_bytes = dense_bytes + expert_bytes + ple_bytes;
    r.n_layer = 40;
    r.n_ctx_train = n_ctx;
    r.kv_per_token_f16_bytes = kv_f16;
    r.ple_direct_supported = (arch == "qwen4exp" && ple_bytes > 0);
    std::string reason;
    const bool ok = strata::poly::probe_detail::is_arch_supported_on_backend(arch, backend, reason);
    r.supported = ok;
    r.reason = reason;
    strata::poly::probe_detail::KvGeomInfo g{};
    g.n_head = 24;
    g.n_kv = 2;
    g.head_dim = 128;
    g.v_dim = 128;
    g.n_rel = 16;
    g.q35_metal_auto_q8 = (arch == "qwen35moe");
    g.muse_metal_auto_q8 = (arch == "muse-glimmer" || arch == "muse_glimmer");
    strata::poly::probe_detail::populate_kv_format_support(arch, backend, ok, g,
                                                           r.supported_kv_formats, r.default_kv_format);
    return r;
}

void test_default_path_untouched() {
    const auto probe = make_probe("qwen4exp", "metal", 3 * kGiB, 21 * kGiB, 11 * kGiB);
    strata::poly::AutoProfileHostInfo host;
    host.backend = "metal";
    host.total_ram_bytes = 16 * kGiB;
    host.avail_ram_bytes = 10 * kGiB;

    strata::poly::AutoProfileOptions opt;
    opt.metal_balanced = false;
    opt.kv_format = strata::poly::kAutoProfileKvAuto;
    opt.ple_direct = 0;
    opt.vram_reserve_mib = -1;
    opt.ram_experts_mib = -2;

    const auto orig = opt;
    const strata::poly::AutoProfileExplicitFlags flags{};
    const auto dec = strata::poly::apply_auto_profile("", probe, host, flags, opt);
    CHECK(dec.ok);
    CHECK(!dec.applied);
    CHECK(opt.metal_balanced == orig.metal_balanced);
    CHECK(opt.kv_format == orig.kv_format);
    CHECK(opt.ple_direct == orig.ple_direct);
    CHECK(opt.vram_reserve_mib == orig.vram_reserve_mib);
    CHECK(opt.ram_experts_mib == orig.ram_experts_mib);
}

void test_unknown_profile_rejected() {
    CHECK(strata::poly::is_known_auto_profile("linger"));
    CHECK(!strata::poly::is_known_auto_profile(""));
    CHECK(!strata::poly::is_known_auto_profile("unknown"));
    CHECK(!strata::poly::is_known_auto_profile("LINGER"));
    CHECK(!strata::poly::is_known_auto_profile("default"));

    const auto probe = make_probe("qwen4exp", "cuda", 3 * kGiB, 21 * kGiB, 11 * kGiB);
    strata::poly::AutoProfileHostInfo host;
    host.backend = "cuda";
    host.total_ram_bytes = 16 * kGiB;
    host.avail_ram_bytes = 12 * kGiB;
    host.total_vram_bytes = 8 * kGiB;
    host.free_vram_bytes = 7 * kGiB;

    strata::poly::AutoProfileOptions opt;
    opt.kv_format = strata::poly::kAutoProfileKvFp16;
    opt.ple_direct = 0;
    opt.vram_reserve_mib = -1;
    opt.ram_experts_mib = -2;

    const auto dec = strata::poly::apply_auto_profile("bogus_profile", probe, host, {}, opt);
    CHECK(!dec.ok);
    CHECK(!dec.applied);
    CHECK(!dec.error.empty());
    CHECK(dec.error.find("bogus_profile") != std::string::npos);
    // Options untouched on error:
    CHECK(opt.kv_format == strata::poly::kAutoProfileKvFp16);
    CHECK(opt.ple_direct == 0);
    CHECK(opt.vram_reserve_mib == -1);
    CHECK(opt.ram_experts_mib == -2);
}

void test_metal_linger_tiers() {
    const auto q4_probe = make_probe("qwen4exp", "metal", 3 * kGiB, 21 * kGiB, 11 * kGiB);

    // 1. Metal 16 GB + qwen4exp: balanced, q8_0, ple_direct=1
    {
        strata::poly::AutoProfileHostInfo host;
        host.backend = "metal";
        host.total_ram_bytes = 16 * kGiB;
        host.avail_ram_bytes = 11 * kGiB;

        strata::poly::AutoProfileOptions opt;
        opt.metal_balanced = false;
        opt.kv_format = strata::poly::kAutoProfileKvAuto;
        opt.ple_direct = 0;

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.metal_balanced == true);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvQ8_0);
        CHECK(opt.ple_direct == 1);
    }

    // 2. Metal 24 GB + qwen4exp: balanced, q8_0, ple_direct=1 (total_ram <= 24 GiB)
    {
        strata::poly::AutoProfileHostInfo host;
        host.backend = "metal";
        host.total_ram_bytes = 24 * kGiB;
        host.avail_ram_bytes = 18 * kGiB;

        strata::poly::AutoProfileOptions opt;
        opt.kv_format = strata::poly::kAutoProfileKvAuto;
        opt.ple_direct = 0;

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.metal_balanced == true);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvQ8_0);
        CHECK(opt.ple_direct == 1);
    }

    // 3. Metal 64 GB ample avail RAM + qwen4exp: balanced, q8_0, ple_direct stays 0 (mmap)
    {
        strata::poly::AutoProfileHostInfo host;
        host.backend = "metal";
        host.total_ram_bytes = 64 * kGiB;
        host.avail_ram_bytes = 52 * kGiB;  // >= 35 GiB + 4 GiB

        strata::poly::AutoProfileOptions opt;
        opt.kv_format = strata::poly::kAutoProfileKvAuto;
        opt.ple_direct = 0;

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.metal_balanced == true);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvQ8_0);
        CHECK(opt.ple_direct == 0);
    }

    // 4. Metal 64 GB tight avail RAM (< total_file_bytes + 4 GiB) -> triggers ple_direct=1
    {
        strata::poly::AutoProfileHostInfo host;
        host.backend = "metal";
        host.total_ram_bytes = 64 * kGiB;
        host.avail_ram_bytes = 30 * kGiB;  // < 35 GiB + 4 GiB

        strata::poly::AutoProfileOptions opt;
        opt.kv_format = strata::poly::kAutoProfileKvAuto;
        opt.ple_direct = 0;

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.ple_direct == 1);
    }

    // 5. Metal + inkling2: multi-slot (--batch > 0) MUST select fp16; single-slot may select q8_0
    {
        const auto ink_probe = make_probe("inkling2_loop", "metal", 3 * kGiB, 14 * kGiB, 0);
        strata::poly::AutoProfileHostInfo host;
        host.backend = "metal";
        host.total_ram_bytes = 24 * kGiB;
        host.avail_ram_bytes = 18 * kGiB;

        strata::poly::AutoProfileOptions opt_multi;
        opt_multi.kv_format = strata::poly::kAutoProfileKvAuto;
        opt_multi.batch = 2;
        const auto d_multi = strata::poly::apply_auto_profile("linger", ink_probe, host, {}, opt_multi);
        CHECK(d_multi.ok && d_multi.applied);
        CHECK(opt_multi.kv_format == strata::poly::kAutoProfileKvFp16);
        CHECK(opt_multi.ple_direct == 0);

        strata::poly::AutoProfileOptions opt_solo;
        opt_solo.kv_format = strata::poly::kAutoProfileKvAuto;
        opt_solo.batch = 0;
        const auto d_solo = strata::poly::apply_auto_profile("linger", ink_probe, host, {}, opt_solo);
        CHECK(d_solo.ok && d_solo.applied);
        CHECK(opt_solo.kv_format == strata::poly::kAutoProfileKvQ8_0);
        CHECK(opt_solo.ple_direct == 0);
    }

    // 6. Metal + dense model (muse-glimmer, expert_bytes=0, ple_bytes=0): q8_0, ple_direct stays 0
    {
        const auto dense_probe = make_probe("muse-glimmer", "metal", 8 * kGiB, 0, 0);
        strata::poly::AutoProfileHostInfo host;
        host.backend = "metal";
        host.total_ram_bytes = 16 * kGiB;
        host.avail_ram_bytes = 10 * kGiB;

        strata::poly::AutoProfileOptions opt;
        opt.kv_format = strata::poly::kAutoProfileKvAuto;
        opt.ple_direct = 0;
        const auto dec = strata::poly::apply_auto_profile("linger", dense_probe, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.metal_balanced == true);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvQ8_0);
        CHECK(opt.ple_direct == 0);
    }
}

void test_cuda_linger_tiers() {
    const auto q4_probe = make_probe("qwen4exp", "cuda", 3 * kGiB, 21 * kGiB, 11 * kGiB);

    // 1. CUDA 8 GB VRAM + 16 GB RAM on Windows -> WDDM reserve floor + ple_direct=1 + q8_0 + adaptive ram_experts
    {
        strata::poly::AutoProfileHostInfo host;
        host.backend = "cuda";
        host.is_windows = true;
        host.total_ram_bytes = 16 * kGiB;
        host.avail_ram_bytes = 12 * kGiB;
        host.total_vram_bytes = 8 * kGiB;
        host.free_vram_bytes = 7 * kGiB;

        strata::poly::AutoProfileOptions opt;
        opt.kv_format = strata::poly::kAutoProfileKvFp16;
        opt.ple_direct = 0;
        opt.vram_reserve_mib = -1;
        opt.ram_experts_mib = -2;

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvQ8_0);
        CHECK(opt.ple_direct == 1);
        CHECK(opt.vram_reserve_mib >= 512);
        CHECK(opt.ram_experts_mib < -1);
    }

    // 2. CUDA 8 GB VRAM + 32 GB RAM (avail 24 GiB < dense+cold+ple+4GiB ~35 GiB) -> ple_direct=1
    {
        strata::poly::AutoProfileHostInfo host;
        host.backend = "cuda";
        host.is_windows = false;
        host.total_ram_bytes = 32 * kGiB;
        host.avail_ram_bytes = 24 * kGiB;
        host.total_vram_bytes = 8 * kGiB;
        host.free_vram_bytes = 7 * kGiB;

        strata::poly::AutoProfileOptions opt;
        opt.kv_format = strata::poly::kAutoProfileKvFp16;
        opt.ple_direct = 0;

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvQ8_0);
        CHECK(opt.ple_direct == 1);
        CHECK(opt.vram_reserve_mib == 512);
        CHECK(opt.ram_experts_mib == -2);
    }

    // 3. CUDA 8 GB VRAM + 64 GB RAM (avail 56 GiB >= dense+cold+ple+4GiB) -> ple_direct stays 0
    {
        strata::poly::AutoProfileHostInfo host;
        host.backend = "cuda";
        host.is_windows = false;
        host.total_ram_bytes = 64 * kGiB;
        host.avail_ram_bytes = 56 * kGiB;
        host.total_vram_bytes = 8 * kGiB;
        host.free_vram_bytes = 7 * kGiB;

        strata::poly::AutoProfileOptions opt;
        opt.kv_format = strata::poly::kAutoProfileKvFp16;
        opt.ple_direct = 0;

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvQ8_0);
        CHECK(opt.ple_direct == 0);
        CHECK(opt.vram_reserve_mib == 256);
    }

    // 4. Windows WDDM floor respected even when RAM is ample on 8 GB card
    {
        strata::poly::AutoProfileHostInfo host;
        host.backend = "cuda";
        host.is_windows = true;
        host.total_ram_bytes = 64 * kGiB;
        host.avail_ram_bytes = 56 * kGiB;
        host.total_vram_bytes = 8 * kGiB;
        host.free_vram_bytes = 7 * kGiB;

        strata::poly::AutoProfileOptions opt_solo;
        opt_solo.batch = 0;
        const auto d_solo = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt_solo);
        CHECK(d_solo.ok && opt_solo.vram_reserve_mib >= 384);

        strata::poly::AutoProfileOptions opt_batch;
        opt_batch.batch = 4;
        const auto d_batch = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt_batch);
        CHECK(d_batch.ok && opt_batch.vram_reserve_mib >= 512);
    }
}

void test_explicit_overrides_always_win() {
    // 1. Metal explicit overrides (--ple-mmap, --kv fp16, --metal-memory legacy)
    {
        const auto q4_probe = make_probe("qwen4exp", "metal", 3 * kGiB, 21 * kGiB, 11 * kGiB);
        strata::poly::AutoProfileHostInfo host;
        host.backend = "metal";
        host.total_ram_bytes = 16 * kGiB;
        host.avail_ram_bytes = 10 * kGiB;

        strata::poly::AutoProfileExplicitFlags flags;
        flags.kv_explicit = true;
        flags.metal_memory_explicit = true;
        flags.ple_direct_explicit = true;

        strata::poly::AutoProfileOptions opt;
        opt.metal_balanced = false;                           // --metal-memory legacy
        opt.kv_format = strata::poly::kAutoProfileKvFp16;     // --kv fp16
        opt.ple_direct = 0;                                   // --ple-mmap

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, flags, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.metal_balanced == false);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvFp16);
        CHECK(opt.ple_direct == 0);
    }

    // 2. CUDA explicit overrides (--ple-mmap, --kv fp16, --ram-experts-mib 2048, --vram-reserve-mib 1024)
    {
        const auto q4_probe = make_probe("qwen4exp", "cuda", 3 * kGiB, 21 * kGiB, 11 * kGiB);
        strata::poly::AutoProfileHostInfo host;
        host.backend = "cuda";
        host.is_windows = true;
        host.total_ram_bytes = 16 * kGiB;
        host.avail_ram_bytes = 10 * kGiB;
        host.total_vram_bytes = 8 * kGiB;
        host.free_vram_bytes = 7 * kGiB;

        strata::poly::AutoProfileExplicitFlags flags;
        flags.kv_explicit = true;
        flags.ple_direct_explicit = true;
        flags.vram_reserve_explicit = true;
        flags.ram_experts_explicit = true;

        strata::poly::AutoProfileOptions opt;
        opt.kv_format = strata::poly::kAutoProfileKvFp16;
        opt.ple_direct = 0;
        opt.vram_reserve_mib = 1024;
        opt.ram_experts_mib = 2048;

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, flags, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvFp16);
        CHECK(opt.ple_direct == 0);
        CHECK(opt.vram_reserve_mib == 1024);
        CHECK(opt.ram_experts_mib == 2048);
    }

    // 3. --basinkv prevents linger from changing kv_format away from fp16/auto
    {
        const auto q4_probe = make_probe("qwen4exp", "cuda", 3 * kGiB, 21 * kGiB, 11 * kGiB);
        strata::poly::AutoProfileHostInfo host;
        host.backend = "cuda";
        host.total_ram_bytes = 32 * kGiB;
        host.avail_ram_bytes = 24 * kGiB;
        host.total_vram_bytes = 16 * kGiB;
        host.free_vram_bytes = 14 * kGiB;

        strata::poly::AutoProfileOptions opt;
        opt.basinkv = true;
        opt.kv_format = strata::poly::kAutoProfileKvFp16;

        const auto dec = strata::poly::apply_auto_profile("linger", q4_probe, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvFp16);
    }
}

void test_all_architectures_pick_legal_kv() {
    const std::vector<std::string> archs = {
        "qwen4exp",     "qwen35moe",   "clover_moe", "gemma4",       "glm5-next",    "glm5next",
        "deepseek4",    "lfm2moe",     "flint",      "kolibri1",     "inkling2_loop","inkling2",
        "nemochonk",    "muse-glimmer","muse_glimmer","qwen3next",   "laguna",
    };
    const std::vector<std::string> backends = {"metal", "cuda", "hip", "sycl"};

    for (const auto& backend : backends) {
        for (const auto& arch : archs) {
            const auto probe = make_probe(arch, backend, 2 * kGiB, 8 * kGiB, arch == "qwen4exp" ? 4 * kGiB : 0);
            if (!probe.supported) continue;
            for (int batch : {0, 2}) {
                strata::poly::AutoProfileHostInfo host;
                host.backend = backend;
                host.total_ram_bytes = 32 * kGiB;
                host.avail_ram_bytes = 24 * kGiB;
                host.total_vram_bytes = backend == "metal" ? 0 : 12 * kGiB;
                host.free_vram_bytes = backend == "metal" ? 0 : 10 * kGiB;

                strata::poly::AutoProfileOptions opt;
                opt.batch = batch;
                opt.kv_format = backend == "metal" ? strata::poly::kAutoProfileKvAuto
                                                   : strata::poly::kAutoProfileKvFp16;
                const auto dec = strata::poly::apply_auto_profile("linger", probe, host, {}, opt);
                CHECK(dec.ok && dec.applied);
                const char* picked = strata::poly::auto_profile_kv_name(opt.kv_format);
                CHECK(strata::poly::probe_supports_kv_format(probe, picked));
                if ((arch == "inkling2" || arch == "inkling2_loop") && batch > 0) {
                    CHECK(opt.kv_format == strata::poly::kAutoProfileKvFp16);
                }
                if (arch == "gemma4" || arch == "glm5-next" || arch == "glm5next" || arch == "deepseek4" ||
                    arch == "qwen3next" || backend == "sycl") {
                    CHECK(opt.kv_format == strata::poly::kAutoProfileKvFp16);
                }
            }
        }
    }

    // Defensive SYCL guard: even with a synthetic probe claiming q8_0 support, SYCL MUST stay on fp16.
    {
        auto synthetic = make_probe("qwen4exp", "sycl", 3 * kGiB, 21 * kGiB, 11 * kGiB);
        CHECK(synthetic.supported_kv_formats == (std::vector<std::string>{"fp16"}));
        synthetic.supported_kv_formats.push_back("q8_0");  // hostile/synthetic probe
        strata::poly::AutoProfileHostInfo host;
        host.backend = "sycl";
        host.total_ram_bytes = 32 * kGiB;
        host.avail_ram_bytes = 24 * kGiB;
        strata::poly::AutoProfileOptions opt;
        opt.kv_format = strata::poly::kAutoProfileKvFp16;
        const auto dec = strata::poly::apply_auto_profile("linger", synthetic, host, {}, opt);
        CHECK(dec.ok && dec.applied);
        CHECK(opt.kv_format == strata::poly::kAutoProfileKvFp16);
        CHECK(opt.ple_direct == 1);
    }
}

}  // namespace

int main() {
    test_default_path_untouched();
    test_unknown_profile_rejected();
    test_metal_linger_tiers();
    test_cuda_linger_tiers();
    test_explicit_overrides_always_win();
    test_all_architectures_pick_legal_kv();

    if (g_failures == 0) {
        std::printf("poly_auto_profile_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "poly_auto_profile_test: %d FAILURE(S)\n", g_failures);
    return 1;
}
