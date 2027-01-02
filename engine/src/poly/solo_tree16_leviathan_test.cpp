// src/poly/solo_tree16_leviathan_test.cpp - Standalone CPU proofs & unit tests for
// C=1 Solo Lossless Multi-Branch Residual Tree16-Leviathan (TVD == 0).
#define STRATA_POLY_SAMPLER_STANDALONE 1
#define STRATA_POLY_SOLO_TREE16_STANDALONE 1

#include "sampler.hpp"
#include "solo_tree16_leviathan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace strata::poly {

int most_likely(const float* logits, int n) {
    int best = 0;
    float bv = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > bv) {
            bv = logits[i];
            best = i;
        }
    }
    return best;
}

}  // namespace strata::poly

namespace {

using namespace strata::poly;

int g_fail = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "solo_tree16_leviathan_test:%d: FAIL: %s\n", line, msg);
        ++g_fail;
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

// ---- Portable 128-bit Exact Rational Arithmetic (MSVC + GCC + Clang, zero __int128) ----
struct U128 {
    uint64_t hi = 0;
    uint64_t lo = 0;

    constexpr U128() = default;
    constexpr U128(uint64_t v) : hi(0), lo(v) {}
    constexpr U128(uint64_t h, uint64_t l) : hi(h), lo(l) {}

    bool is_zero() const { return hi == 0 && lo == 0; }
    bool operator==(const U128& o) const { return hi == o.hi && lo == o.lo; }
    bool operator!=(const U128& o) const { return !(*this == o); }
    bool operator<(const U128& o) const { return hi != o.hi ? hi < o.hi : lo < o.lo; }
    bool operator>=(const U128& o) const { return !(*this < o); }

    static U128 add(const U128& a, const U128& b) {
        const uint64_t lo = a.lo + b.lo;
        const uint64_t c = (lo < a.lo) ? 1ULL : 0ULL;
        const bool ov = (a.hi > UINT64_MAX - b.hi) || (c != 0ULL && a.hi + b.hi == UINT64_MAX);
        CHECK(!ov);
        return {a.hi + b.hi + c, lo};
    }

    static U128 sub(const U128& a, const U128& b) {
        CHECK(a >= b);
        const uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
        return {a.hi - b.hi - borrow, a.lo - b.lo};
    }

    static U128 mul_u64(uint64_t x, uint64_t y) {
        const uint64_t x0 = x & 0xFFFFFFFFULL, x1 = x >> 32;
        const uint64_t y0 = y & 0xFFFFFFFFULL, y1 = y >> 32;
        const uint64_t p00 = x0 * y0;
        const uint64_t p01 = x0 * y1;
        const uint64_t p10 = x1 * y0;
        const uint64_t p11 = x1 * y1;
        const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
        const uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
        const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
        return {hi, lo};
    }

    static U128 mul(const U128& a, const U128& b) {
        if (a.is_zero() || b.is_zero()) return {0, 0};
        CHECK(a.hi == 0 || b.hi == 0);
        U128 res = mul_u64(a.lo, b.lo);
        if (a.hi != 0) {
            const U128 t = mul_u64(a.hi, b.lo);
            CHECK(t.hi == 0);
            CHECK(res.hi <= UINT64_MAX - t.lo);
            res.hi += t.lo;
        }
        if (b.hi != 0) {
            const U128 t = mul_u64(b.hi, a.lo);
            CHECK(t.hi == 0);
            CHECK(res.hi <= UINT64_MAX - t.lo);
            res.hi += t.lo;
        }
        return res;
    }

    static void divmod(const U128& a, const U128& b, U128& q_out, U128& r_out) {
        CHECK(!b.is_zero());
        U128 q{0, 0}, r{0, 0};
        for (int bit = 127; bit >= 0; --bit) {
            r.hi = (r.hi << 1) | (r.lo >> 63);
            r.lo = (r.lo << 1) | ((bit >= 64) ? ((a.hi >> (bit - 64)) & 1ULL) : ((a.lo >> bit) & 1ULL));
            if (r >= b) {
                r = sub(r, b);
                if (bit >= 64) q.hi |= (1ULL << (bit - 64));
                else q.lo |= (1ULL << bit);
            }
        }
        q_out = q;
        r_out = r;
    }

    static U128 div(const U128& a, const U128& b) {
        U128 q, r;
        divmod(a, b, q, r);
        return q;
    }

    static U128 gcd(U128 a, U128 b) {
        while (!b.is_zero()) {
            U128 q, r;
            divmod(a, b, q, r);
            a = b;
            b = r;
        }
        return a.is_zero() ? U128{0, 1} : a;
    }
};

struct Rat {
    bool neg = false;
    U128 num{0, 0};
    U128 den{0, 1};

    bool is_zero() const { return num.is_zero(); }
    bool is_pos() const { return !neg && !num.is_zero(); }

    static Rat zero() { return {false, U128{0, 0}, U128{0, 1}}; }
    static Rat one() { return {false, U128{0, 1}, U128{0, 1}}; }

    static Rat make_u(bool is_neg, const U128& n, const U128& d) {
        CHECK(!d.is_zero());
        if (n.is_zero()) return zero();
        const U128 g = U128::gcd(n, d);
        return {is_neg, U128::div(n, g), U128::div(d, g)};
    }

    static Rat make(int64_t n, int64_t d) {
        CHECK(d != 0);
        const bool is_neg = (n < 0) != (d < 0);
        const uint64_t un = (n < 0) ? (static_cast<uint64_t>(-(n + 1)) + 1ULL) : static_cast<uint64_t>(n);
        const uint64_t ud = (d < 0) ? (static_cast<uint64_t>(-(d + 1)) + 1ULL) : static_cast<uint64_t>(d);
        return make_u(is_neg, U128{0, un}, U128{0, ud});
    }

    Rat operator-() const { return is_zero() ? *this : Rat{!neg, num, den}; }

    Rat operator+(const Rat& o) const {
        if (is_zero()) return o;
        if (o.is_zero()) return *this;
        const U128 g = U128::gcd(den, o.den);
        const U128 da = U128::div(den, g);
        const U128 db = U128::div(o.den, g);
        const U128 na = U128::mul(num, db);
        const U128 nb = U128::mul(o.num, da);
        const U128 new_den = U128::mul(den, db);
        if (neg == o.neg) return make_u(neg, U128::add(na, nb), new_den);
        if (na >= nb) return make_u(neg, U128::sub(na, nb), new_den);
        return make_u(o.neg, U128::sub(nb, na), new_den);
    }

    Rat operator-(const Rat& o) const { return (*this) + (-o); }

    Rat operator*(const Rat& o) const {
        if (is_zero() || o.is_zero()) return zero();
        const U128 g1 = U128::gcd(num, o.den);
        const U128 g2 = U128::gcd(o.num, den);
        return make_u(neg != o.neg,
                      U128::mul(U128::div(num, g1), U128::div(o.num, g2)),
                      U128::mul(U128::div(den, g2), U128::div(o.den, g1)));
    }

    Rat operator/(const Rat& o) const {
        CHECK(!o.is_zero());
        return (*this) * Rat{o.neg, o.den, o.num};
    }

    bool operator<(const Rat& o) const {
        if (neg != o.neg) return neg;
        const U128 g = U128::gcd(den, o.den);
        const U128 lhs = U128::mul(num, U128::div(o.den, g));
        const U128 rhs = U128::mul(o.num, U128::div(den, g));
        return neg ? (rhs < lhs) : (lhs < rhs);
    }

    bool operator>(const Rat& o) const { return o < *this; }
    bool operator>=(const Rat& o) const { return !(*this < o); }
    bool operator==(const Rat& o) const { return neg == o.neg && num == o.num && den == o.den; }
    Rat abs() const { return {false, num, den}; }
};

Rat rat_max0(const Rat& a) { return a.is_pos() ? a : Rat::zero(); }

constexpr int kSmallV = 5;

using RatDist = std::array<Rat, kSmallV>;

RatDist normalize_rat(const RatDist& w) {
    Rat s = Rat::zero();
    for (int i = 0; i < kSmallV; ++i) s = s + w[i];
    RatDist out{};
    if (s.is_zero()) return out;
    for (int i = 0; i < kSmallV; ++i) out[i] = w[i] / s;
    return out;
}

// Compute exact marginal output distribution of multi-sibling residual rejection sampling
// over an adaptive filtration-safe without-replacement tree of depth 1 (up to 3 siblings),
// where whether child j+1 is drawn may depend deterministically on previously drawn siblings.
RatDist exact_marginal_without_replacement(const RatDist& p, const RatDist& base_q,
                                           bool adaptive_width, bool violate_order_by_sort) {
    RatDist marginal{};
    for (int y = 0; y < kSmallV; ++y) marginal[y] = Rat::zero();

    auto eval_sequence = [&](const std::vector<int>& xs, const std::vector<RatDist>& qs, const Rat& path_prob) {
        std::vector<int> ord_x = xs;
        std::vector<RatDist> ord_q = qs;
        if (violate_order_by_sort && ord_x.size() >= 2) {
            // Deliberate filtration violation: sort drawn siblings by ascending token id after drawing.
            std::vector<size_t> perm(ord_x.size());
            std::iota(perm.begin(), perm.end(), 0u);
            std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) { return ord_x[a] < ord_x[b]; });
            std::vector<int> nx(ord_x.size());
            std::vector<RatDist> nq(ord_q.size());
            for (size_t i = 0; i < perm.size(); ++i) {
                nx[i] = ord_x[perm[i]];
                nq[i] = ord_q[perm[i]];
            }
            ord_x = std::move(nx);
            ord_q = std::move(nq);
        }

        RatDist cur_p = p;
        Rat alive_prob = path_prob;
        for (size_t j = 0; j < ord_x.size(); ++j) {
            const int x = ord_x[j];
            const RatDist& qj = ord_q[j];
            Rat alpha = Rat::zero();
            if (qj[x].is_pos() && cur_p[x].is_pos()) {
                alpha = (cur_p[x] >= qj[x]) ? Rat::one() : (cur_p[x] / qj[x]);
            }
            marginal[x] = marginal[x] + alive_prob * alpha;
            const Rat rej = Rat::one() - alpha;
            alive_prob = alive_prob * rej;
            if (alive_prob.is_zero()) return;

            RatDist res{};
            Rat res_sum = Rat::zero();
            for (int y = 0; y < kSmallV; ++y) {
                res[y] = rat_max0(cur_p[y] - qj[y]);
                res_sum = res_sum + res[y];
            }
            if (res_sum.is_zero()) {
                for (int y = 0; y < kSmallV; ++y) marginal[y] = marginal[y] + alive_prob * cur_p[y];
                return;
            }
            cur_p = normalize_rat(res);
        }
        for (int y = 0; y < kSmallV; ++y) marginal[y] = marginal[y] + alive_prob * cur_p[y];
    };

    const RatDist q0 = normalize_rat(base_q);
    for (int x0 = 0; x0 < kSmallV; ++x0) {
        if (q0[x0].is_zero()) continue;
        // Build q1 without x0
        RatDist b1 = base_q;
        b1[x0] = Rat::zero();
        Rat s1 = Rat::zero();
        for (int i = 0; i < kSmallV; ++i) s1 = s1 + b1[i];
        // Adaptive filtration-safe stopping rule: stop at 1 child if x0 == 0, else draw 2nd sibling
        const bool draw_second = s1.is_pos() && (!adaptive_width || x0 != 0);
        if (!draw_second) {
            eval_sequence({x0}, {q0}, q0[x0]);
            continue;
        }
        const RatDist q1 = normalize_rat(b1);
        for (int x1 = 0; x1 < kSmallV; ++x1) {
            if (q1[x1].is_zero()) continue;
            RatDist b2 = b1;
            b2[x1] = Rat::zero();
            Rat s2 = Rat::zero();
            for (int i = 0; i < kSmallV; ++i) s2 = s2 + b2[i];
            // Adaptive rule: draw 3rd sibling only when (x0 + x1) is odd
            const bool draw_third = s2.is_pos() && (!adaptive_width || ((x0 + x1) & 1) != 0);
            if (!draw_third) {
                eval_sequence({x0, x1}, {q0, q1}, q0[x0] * q1[x1]);
                continue;
            }
            const RatDist q2 = normalize_rat(b2);
            for (int x2 = 0; x2 < kSmallV; ++x2) {
                if (q2[x2].is_zero()) continue;
                eval_sequence({x0, x1, x2}, {q0, q1, q2}, q0[x0] * q1[x1] * q2[x2]);
            }
        }
    }
    return marginal;
}

Rat compute_exact_tvd(const RatDist& a, const RatDist& b) {
    Rat sum = Rat::zero();
    for (int i = 0; i < kSmallV; ++i) sum = sum + (a[i] - b[i]).abs();
    return sum * Rat::make(1, 2);
}

void test_exact_rational_tvd_zero() {
    // Sanity-check portable U128 arithmetic across the 64-bit limb boundary before using Rat.
    {
        const U128 max64{0, UINT64_MAX};
        const U128 sq = U128::mul(max64, max64);
        CHECK(sq.hi == UINT64_MAX - 1ULL && sq.lo == 1ULL);
        U128 q, r;
        U128::divmod(sq, max64, q, r);
        CHECK(q == max64 && r.is_zero());
        const U128 sum = U128::add(max64, U128{0, 1});
        CHECK(sum.hi == 1ULL && sum.lo == 0ULL);
        const U128 g_val = U128::gcd(U128::mul(U128(1000000007ULL), U128(999999937ULL)),
                                     U128::mul(U128(1000000007ULL), U128(123456789ULL)));
        CHECK(g_val == U128(1000000007ULL));
    }

    auto mk = [](std::array<int, kSmallV> v) -> RatDist {
        RatDist d{};
        for (int i = 0; i < kSmallV; ++i) d[i] = Rat::make(v[i], 1);
        return normalize_rat(d);
    };

    struct Case {
        const char* name;
        RatDist p;
        RatDist q;
        bool adaptive;
    };

    // Case 1e tests duplicate-ID merging: raw {0:15, 0:15, 1:30, 2:25, 3:15, 4:0} -> merged {30, 30, 25, 15, 0}
    const RatDist merged_dup_q = mk({15 + 15, 30, 25, 15, 0});

    const Case cases[] = {
        {"skewed_fixed3", mk({40, 25, 20, 10, 5}), mk({10, 35, 30, 15, 10}), false},
        {"skewed_adaptive", mk({40, 25, 20, 10, 5}), mk({10, 35, 30, 15, 10}), true},
        {"p_has_zeros", mk({50, 0, 30, 0, 20}), mk({15, 25, 20, 25, 15}), true},
        {"q_has_zeros", mk({20, 20, 20, 20, 20}), mk({60, 40, 0, 0, 0}), false},
        {"q_one_hot", mk({10, 30, 25, 20, 15}), mk({0, 100, 0, 0, 0}), false},
        {"p_equals_q", mk({30, 25, 20, 15, 10}), mk({30, 25, 20, 15, 10}), true},
        {"merged_duplicates", mk({12, 28, 35, 15, 10}), merged_dup_q, true},
        // Adaptive F_{t-1} tail-branching case: 95% mode stops at 1 child, 5% tail dynamically adds 2nd sibling.
        {"tail5_triggers_2nd_sibling", mk({50, 20, 15, 10, 5}), mk({95, 2, 1, 1, 1}), true},
    };

    for (const auto& c : cases) {
        const RatDist m = exact_marginal_without_replacement(c.p, c.q, c.adaptive, /*violate_order_by_sort=*/false);
        const Rat tvd = compute_exact_tvd(m, c.p);
        if (!(tvd == Rat::zero())) {
            std::fprintf(stderr, "FAIL exact TVD != 0/1 on case %s\n", c.name);
            ++g_fail;
        }
        CHECK(tvd == Rat::zero());
    }

    // Negative control: violating filtration via post-draw sibling sorting MUST yield TVD > 0.
    const RatDist bad_m = exact_marginal_without_replacement(
        mk({40, 25, 20, 10, 5}), mk({10, 35, 30, 15, 10}), false, /*violate_order_by_sort=*/true);
    const Rat bad_tvd = compute_exact_tvd(bad_m, mk({40, 25, 20, 10, 5}));
    CHECK(bad_tvd.is_pos());
}

// ---- BF16 & Q4_0 Encoding Helpers for Synthetic DFlash2 Views ----
uint16_t f32_to_bf16_trunc(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

uint16_t f32_to_f16_exact(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t frac = bits & 0x007FFFFFu;
    if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (frac ? 1u : 0u));
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -24) return sign;
    if (exp < -14) {
        const uint32_t mant = (0x00800000u | frac) >> static_cast<unsigned>(-14 - exp + 13);
        return static_cast<uint16_t>(sign | (mant & 0x03FFu));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | (frac >> 13));
}

float ref_f16_to_f32(uint16_t h) {
    const int sign = (h & 0x8000u) ? -1 : 1;
    const int exp = (h >> 10) & 0x1F;
    const int frac = h & 0x03FF;
    if (exp == 0) return static_cast<float>(sign) * std::ldexp(static_cast<float>(frac), -24);
    if (exp == 31) return frac ? std::numeric_limits<float>::quiet_NaN()
                               : (sign * std::numeric_limits<float>::infinity());
    return static_cast<float>(sign) * std::ldexp(static_cast<float>(1024 + frac), exp - 25);
}

struct SyntheticDf2Fixture {
    int vocab = 128;
    int rank = 256;
    int ndraft = 7;
    bool cb_q4 = false;
    float out_mult = 1.0f;
    float softcap = 0.0f;
    std::vector<float> hsel;
    std::vector<float> topval;
    std::vector<int32_t> toptok;
    std::vector<uint16_t> pred_bf16;
    std::vector<uint16_t> succ_bf16;
    std::vector<uint8_t> pred_q4;
    std::vector<uint8_t> succ_q4;

    void init(uint64_t seed, int v, int r, int nd, bool q4, float mult = 1.0f, float cap = 0.0f) {
        vocab = v;
        rank = r;
        ndraft = nd;
        cb_q4 = q4;
        out_mult = mult;
        softcap = cap;
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> u_small(-0.18f, 0.18f);
        std::uniform_real_distribution<float> u_logit(-1.5f, 3.0f);

        hsel.resize(static_cast<size_t>(ndraft) * static_cast<size_t>(rank));
        for (float& x : hsel) x = u_small(rng);

        topval.resize(static_cast<size_t>(ndraft) * 16u);
        toptok.resize(static_cast<size_t>(ndraft) * 16u);
        for (int row = 0; row < ndraft; ++row) {
            std::vector<int32_t> ids(static_cast<size_t>(vocab));
            std::iota(ids.begin(), ids.end(), 0);
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int j = 0; j < 16; ++j) {
                toptok[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] = ids[static_cast<size_t>(j)];
                topval[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] =
                    3.0f - 0.28f * static_cast<float>(j) + 0.15f * u_logit(rng);
            }
        }

        if (!q4) {
            pred_bf16.resize(static_cast<size_t>(vocab) * static_cast<size_t>(rank));
            succ_bf16.resize(static_cast<size_t>(vocab) * static_cast<size_t>(rank));
            for (uint16_t& x : pred_bf16) x = f32_to_bf16_trunc(u_small(rng));
            for (uint16_t& x : succ_bf16) x = f32_to_bf16_trunc(u_small(rng));
        } else {
            const size_t n_blks = static_cast<size_t>(rank >> 5);
            const size_t row_bytes = n_blks * 18u;
            pred_q4.resize(static_cast<size_t>(vocab) * row_bytes);
            succ_q4.resize(static_cast<size_t>(vocab) * row_bytes);
            auto fill_q4 = [&](std::vector<uint8_t>& buf) {
                std::uniform_int_distribution<int> nib(0, 15);
                for (int t = 0; t < vocab; ++t) {
                    for (size_t b = 0; b < n_blks; ++b) {
                        uint8_t* blk = buf.data() + static_cast<size_t>(t) * row_bytes + b * 18u;
                        const float d = (b == 0 && (t & 7) == 0)
                                            ? std::ldexp(3.0f, -20)   // subnormal fp16 scale
                                            : (0.015f * ((t & 1) ? -1.0f : 1.0f) * static_cast<float>((b % 4) + 1));
                        const uint16_t d16 = f32_to_f16_exact(d);
                        blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
                        blk[1] = static_cast<uint8_t>(d16 >> 8);
                        for (int j = 0; j < 16; ++j) {
                            const uint8_t lo = static_cast<uint8_t>(nib(rng));
                            const uint8_t hi = static_cast<uint8_t>(nib(rng));
                            blk[2 + j] = static_cast<uint8_t>((hi << 4) | lo);
                        }
                    }
                }
            };
            fill_q4(pred_q4);
            fill_q4(succ_q4);
        }
    }

    DFlash2Drafter::SoloDf2SelectorView view() const {
        DFlash2Drafter::SoloDf2SelectorView v{};
        v.hsel = hsel.data();
        v.topval = topval.data();
        v.toptok = toptok.data();
        v.pred_cb = cb_q4 ? static_cast<const void*>(pred_q4.data()) : static_cast<const void*>(pred_bf16.data());
        v.succ_cb = cb_q4 ? static_cast<const void*>(succ_q4.data()) : static_cast<const void*>(succ_bf16.data());
        v.vocab_size = vocab;
        v.rank = rank;
        v.ndraft = ndraft;
        v.out_mult = out_mult;
        v.softcap = softcap;
        v.cb_q4 = cb_q4;
        return v;
    }
};

TopKRow make_topk_row(const std::vector<float>& logits) {
    std::vector<std::pair<float, int32_t>> pairs;
    pairs.reserve(logits.size());
    for (int i = 0; i < static_cast<int>(logits.size()); ++i) {
        pairs.emplace_back(logits[static_cast<size_t>(i)], i);
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    TopKRow tk{};
    tk.count = static_cast<int32_t>(std::min<size_t>(pairs.size(), static_cast<size_t>(TopKRow::kCap)));
    for (int i = 0; i < tk.count; ++i) {
        tk.vals[i] = pairs[static_cast<size_t>(i)].first;
        tk.ids[i] = pairs[static_cast<size_t>(i)].second;
    }
    return tk;
}

// Compute exact target probability vector matching Sampler::pick/verify_leviathan for chi^2 validation.
std::vector<double> compute_exact_target_probs(const std::vector<float>& logits, const Sampling& s) {
    struct C {
        float l;
        int id;
    };
    std::vector<C> c(logits.size());
    for (int i = 0; i < static_cast<int>(logits.size()); ++i) c[static_cast<size_t>(i)] = {logits[i], i};
    std::sort(c.begin(), c.end(), [](const C& a, const C& b) { return a.l != b.l ? a.l > b.l : a.id < b.id; });
    if (s.top_k > 0 && s.top_k < static_cast<int>(c.size())) c.resize(static_cast<size_t>(s.top_k));
    const float top = c[0].l;
    if (s.min_p > 0.f) {
        const float cut = top + std::log(s.min_p);
        size_t keep = 1;
        while (keep < c.size() && c[keep].l >= cut) ++keep;
        c.resize(keep);
    }
    std::vector<double> w(c.size());
    double sum = 0.0;
    for (size_t i = 0; i < c.size(); ++i) {
        w[i] = std::exp(static_cast<double>(c[i].l - top));
        sum += w[i];
    }
    if (s.top_p < 1.f) {
        double cum = 0.0;
        size_t keep = c.size();
        for (size_t i = 0; i < c.size(); ++i) {
            cum += w[i] / sum;
            if (cum >= static_cast<double>(s.top_p)) {
                keep = i + 1;
                break;
            }
        }
        c.resize(keep);
    }
    const double inv_t = 1.0 / static_cast<double>(s.temperature);
    double z = 0.0;
    w.resize(c.size());
    const float m = c[0].l;
    for (size_t i = 0; i < c.size(); ++i) {
        w[i] = std::exp(static_cast<double>(c[i].l - m) * inv_t);
        z += w[i];
    }
    std::vector<double> p(logits.size(), 0.0);
    for (size_t i = 0; i < c.size(); ++i) p[static_cast<size_t>(c[i].id)] = w[i] / z;
    return p;
}

// Upper-tail chi^2 p-value via Wilson-Hilferty + exact regularized incomplete gamma for moderate df.
double chi2_sf(double x, int df) {
    if (df <= 0 || x <= 0.0) return 1.0;
    const double a = 0.5 * static_cast<double>(df);
    const double xx = 0.5 * x;
    // Regularized incomplete gamma Q(a, xx)
    if (xx < a + 1.0) {
        // Series for P(a, xx)
        double ap = a;
        double term = 1.0 / a;
        double sum = term;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0;
            term *= xx / ap;
            sum += term;
            if (std::fabs(term) < std::fabs(sum) * 1e-14) break;
        }
        const double p_low = sum * std::exp(-xx + a * std::log(xx) - std::lgamma(a));
        return std::clamp(1.0 - p_low, 0.0, 1.0);
    }
    // Lentz continued fraction for Q(a, xx)
    double b = xx + 1.0 - a;
    double c = 1.0 / 1e-30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 400; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c;
        if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-14) break;
    }
    return std::clamp(std::exp(-xx + a * std::log(xx) - std::lgamma(a)) * h, 0.0, 1.0);
}

void test_monte_carlo_chi2_and_topk_bit_identity() {
    constexpr int kVocab = 128;
    constexpr int kTrials = 40000;

    Sampling s{};
    s.temperature = 0.85f;
    s.top_k = 20;
    s.top_p = 0.95f;
    s.min_p = 0.02f;
    std::vector<int32_t> history;

    // Deliberately make target logits differ noticeably from DFlash2 proposals so rejections & siblings exercise hard.
    std::vector<float> logits(kVocab, -10.0f);
    std::mt19937_64 l_rng(0xC0FFEE123456ULL);
    std::uniform_real_distribution<float> l_dist(-1.0f, 3.5f);
    for (int i = 0; i < kVocab; ++i) logits[static_cast<size_t>(i)] = l_dist(l_rng);
    // Boost a few specific tokens that overlap partially with DFlash2 top-16
    logits[3] = 5.0f;
    logits[7] = 4.6f;
    logits[11] = 4.2f;
    logits[19] = 3.9f;
    logits[42] = 3.6f;

    const TopKRow tk = make_topk_row(logits);
    const std::vector<double> p_true = compute_exact_target_probs(logits, s);

    struct McCase {
        const char* label;
        int max_n;
        bool q4;
        bool tail5_dynamic;
    };
    const McCase mc_cases[] = {
        {"M=8_uncertain", 8, false, false},
        {"M=8_tail5_dyn", 8, false, true},
        {"M=12_bf16", 12, false, false},
        {"M=16_q4", 16, true, false},
    };

    for (const auto& mc : mc_cases) {
        SyntheticDf2Fixture fix;
        fix.init(0xBEEF0000ULL + static_cast<uint64_t>(mc.max_n) * 17u + (mc.tail5_dynamic ? 99u : 0u),
                 kVocab, 64, 7, mc.q4);
        if (mc.tail5_dynamic) {
            // Zero bilinear weights so exact base_p at every depth has 95% mode + 5% tail:
            // slot 1 (3% mass) is a zero-target-prob token so drawing it rejects on sibling 0 and exercises
            // dynamically-triggered sibling 1 residual acceptance (proving acc_any > acc_first AND TVD == 0).
            int32_t zero_p_tok = 0;
            for (int id = 0; id < kVocab; ++id) {
                if (p_true[static_cast<size_t>(id)] == 0.0) {
                    zero_p_tok = id;
                    break;
                }
            }
            std::fill(fix.hsel.begin(), fix.hsel.end(), 0.0f);
            for (int row = 0; row < fix.ndraft; ++row) {
                fix.toptok[static_cast<size_t>(row) * 16u + 0u] = tk.ids[0];
                fix.topval[static_cast<size_t>(row) * 16u + 0u] = std::log(0.95f) * 0.85f;
                fix.toptok[static_cast<size_t>(row) * 16u + 1u] = zero_p_tok;
                fix.topval[static_cast<size_t>(row) * 16u + 1u] = std::log(0.03f) * 0.85f;
                for (int j = 2; j < 16; ++j) {
                    fix.toptok[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] = tk.ids[j - 1];
                    fix.topval[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] =
                        std::log(0.02f / 14.0f) * 0.85f;
                }
            }
        } else {
            // Seed depth-0 top-16 candidates with significant overlap with target top-k (realistic DFlash2 draft),
            // deliberately shifted in ranking so sibling 0, sibling 1, sibling 2, and residual rejection all fire heavily.
            for (int j = 0; j < 12; ++j) {
                fix.toptok[static_cast<size_t>(j)] = tk.ids[(j + 3) % 14];
                fix.topval[static_cast<size_t>(j)] = 2.6f - 0.14f * static_cast<float>(j);
            }
        }
        const auto view = fix.view();

        Sampler samp_full;
        Sampler samp_topk;
        std::mt19937_64 rng_full(0x1122334455667788ULL + static_cast<uint64_t>(mc.max_n) + (mc.tail5_dynamic ? 1u : 0u));
        std::mt19937_64 rng_topk(0x1122334455667788ULL + static_cast<uint64_t>(mc.max_n) + (mc.tail5_dynamic ? 1u : 0u));

        std::vector<int64_t> counts(kVocab, 0);
        int64_t acc_any = 0;
        int64_t acc_first = 0;
        int64_t single_child_trees = 0;
        int64_t multi_sibling_trees = 0;

        for (int t = 0; t < kTrials; ++t) {
            SoloResidualTree16Result tree_res{};
            const bool ok = build_solo_residual_tree16(
                view, /*anchor=*/5, mc.max_n, /*max_width=*/3, /*depth_decay=*/0.90f, /*draw_temp=*/0.85f,
                /*seed=*/0x9876543210ABCDEFULL, /*counter=*/static_cast<uint64_t>(t), tree_res);
            CHECK(ok && tree_res.valid && static_cast<int>(tree_res.tree.n) == mc.max_n);

            int32_t ch_tok[16];
            const int32_t* ch_q_ids[16];
            const float* ch_q_p[16];
            int ch_q_n[16];
            int nc = 0;
            for (int b = 1; b < static_cast<int>(tree_res.tree.n); ++b) {
                if (tree_res.tree.parent[b] == 0) {
                    ch_tok[nc] = tree_res.tokens[b];
                    ch_q_ids[nc] = tree_res.prop[b].q_ids;
                    ch_q_p[nc] = tree_res.prop[b].q_p;
                    ch_q_n[nc] = tree_res.prop[b].q_n;
                    ++nc;
                }
            }
            CHECK(nc >= 1);
            if (nc == 1) ++single_child_trees;
            else ++multi_sibling_trees;

            int32_t tok_full = -1;
            int acc_idx_full = -2;
            const bool acc_full = samp_full.verify_leviathan_siblings(
                logits.data(), kVocab, s, history, rng_full, ch_tok, ch_q_ids, ch_q_p, ch_q_n, nc,
                tok_full, acc_idx_full, nullptr);

            int32_t tok_tk = -1;
            int acc_idx_tk = -2;
            bool acc_tk = false;
            const bool used_tk = samp_topk.try_verify_leviathan_siblings_from_topk(
                tk, kVocab, s, history, rng_topk, ch_tok, ch_q_ids, ch_q_p, ch_q_n, nc,
                tok_tk, acc_tk, acc_idx_tk, nullptr);

            CHECK(used_tk);
            CHECK(acc_full == acc_tk);
            CHECK(acc_idx_full == acc_idx_tk);
            CHECK(tok_full == tok_tk);
            if (t % 1024 == 0) {
                CHECK(rng_full() == rng_topk());
            }

            if (acc_full) {
                ++acc_any;
                if (acc_idx_full == 0) ++acc_first;
            }
            CHECK(tok_full >= 0 && tok_full < kVocab);
            ++counts[static_cast<size_t>(tok_full)];
        }

        // Verify zero mass outside target support & Pearson chi^2 goodness-of-fit
        double chi2 = 0.0;
        int bins = 0;
        for (int i = 0; i < kVocab; ++i) {
            const double exp_c = p_true[static_cast<size_t>(i)] * static_cast<double>(kTrials);
            if (p_true[static_cast<size_t>(i)] == 0.0) {
                CHECK(counts[static_cast<size_t>(i)] == 0);
            } else if (exp_c >= 5.0) {
                const double diff = static_cast<double>(counts[static_cast<size_t>(i)]) - exp_c;
                chi2 += (diff * diff) / exp_c;
                ++bins;
            }
        }
        const int df = bins - 1;
        const double pval = chi2_sf(chi2, df);
        std::printf("  [MonteCarlo %s] trials=%d single=%lld multi_sib=%lld acc_first=%.4f acc_any=%.4f chi2=%.3f df=%d p=%.4f\n",
                    mc.label, kTrials, static_cast<long long>(single_child_trees),
                    static_cast<long long>(multi_sibling_trees),
                    static_cast<double>(acc_first) / kTrials, static_cast<double>(acc_any) / kTrials,
                    chi2, df, pval);
        if (mc.tail5_dynamic) {
            // ~95% linear single-child trees + ~5% dynamically triggered 2nd sibling trees on tail draws
            CHECK(single_child_trees > kTrials * 8 / 10);
            CHECK(multi_sibling_trees > kTrials / 40);
        } else {
            CHECK(multi_sibling_trees > kTrials / 2);
        }
        CHECK(acc_any > acc_first);
        CHECK(df >= 5);
        CHECK(pval > 0.01);
    }
}

void test_single_child_and_leaf_equivalence() {
    constexpr int kVocab = 128;
    std::mt19937_64 master(0xCAFEBABE00112233ULL);
    std::uniform_real_distribution<float> u_logit(-4.0f, 4.0f);
    std::uniform_real_distribution<float> u_prob(0.01f, 1.0f);
    std::uniform_int_distribution<int> u_tok(0, kVocab - 1);

    Sampler s1, s2;
    for (int iter = 0; iter < 5000; ++iter) {
        std::vector<float> logits(kVocab);
        for (float& x : logits) x = u_logit(master);
        const TopKRow tk = make_topk_row(logits);

        Sampling cfg{};
        cfg.temperature = (iter % 17 == 0) ? 0.0f : (0.2f + 0.1f * static_cast<float>(iter % 15));
        cfg.top_k = (iter % 5 == 0) ? 0 : (4 + (iter % 24));
        cfg.top_p = (iter % 3 == 0) ? 1.0f : 0.88f;
        cfg.min_p = (iter % 4 == 0) ? 0.0f : 0.03f;
        if (iter % 7 == 0) {
            cfg.penalty_repeat = 1.15f;
            cfg.penalty_last_n = 16;
        }
        std::vector<int32_t> hist = {u_tok(master), u_tok(master), u_tok(master)};

        // Build diverse proposal q (q_n=16 with duplicates, q_n=1, null q, or p-like q)
        int32_t q_ids[16] = {};
        float q_p[16] = {};
        int q_n = 0;
        const int32_t* q_ids_ptr = nullptr;
        const float* q_p_ptr = nullptr;
        const int32_t draft_tok = u_tok(master);
        if (iter % 4 == 0) {
            q_n = 16;
            for (int j = 0; j < 16; ++j) {
                q_ids[j] = (j == 0) ? draft_tok : (j == 5 ? q_ids[2] : u_tok(master));
                q_p[j] = u_prob(master);
            }
            q_ids_ptr = q_ids;
            q_p_ptr = q_p;
        } else if (iter % 4 == 1) {
            q_n = 1;
            q_ids[0] = draft_tok;
            q_p[0] = 1.0f;
            q_ids_ptr = q_ids;
            q_p_ptr = q_p;
        } else if (iter % 4 == 2) {
            q_n = 0;  // null q -> one-hot fallback
        } else {
            // Exact match p == q edge case when greedy or uniform
            q_n = 1;
            q_ids[0] = draft_tok;
            q_p[0] = 0.0f;  // non-positive -> one-hot fallback
            q_ids_ptr = q_ids;
            q_p_ptr = q_p;
        }

        const uint64_t rseed = master();
        std::mt19937_64 r1(rseed), r2(rseed);
        int32_t t1 = -1, t2 = -1;
        int acc_idx = -2;
        const bool a1 = s1.verify_leviathan(logits.data(), kVocab, cfg, hist, r1, draft_tok, q_ids_ptr, q_p_ptr, q_n, t1);
        const bool a2 = s2.verify_leviathan_siblings(
            logits.data(), kVocab, cfg, hist, r2, &draft_tok, &q_ids_ptr, &q_p_ptr, &q_n, 1, t2, acc_idx);
        CHECK(a1 == a2);
        CHECK(t1 == t2);
        CHECK(acc_idx == (a2 ? 0 : -1));
        CHECK(r1() == r2());

        // TopKRow path parity for n_children == 1
        std::mt19937_64 r3(rseed), r4(rseed);
        int32_t t3 = -1, t4 = -1;
        bool a3 = false, a4 = false;
        int acc_idx_tk = -2;
        const bool u3 = s1.try_verify_leviathan_from_topk(
            tk, kVocab, cfg, hist, r3, draft_tok, q_ids_ptr, q_p_ptr, q_n, t3, a3);
        const bool u4 = s2.try_verify_leviathan_siblings_from_topk(
            tk, kVocab, cfg, hist, r4, &draft_tok, &q_ids_ptr, &q_p_ptr, &q_n, 1, t4, a4, acc_idx_tk);
        CHECK(u3 == u4);
        if (u3) {
            CHECK(a3 == a4);
            CHECK(t3 == t4);
            CHECK(acc_idx_tk == (a4 ? 0 : -1));
            CHECK(r3() == r4());
        }

        // Leaf bonus (n_children == 0) == pick() / try_pick_from_topk()
        if (iter < 1000) {
            std::mt19937_64 r5(rseed), r6(rseed);
            const int32_t p_tok = s1.pick(logits.data(), kVocab, cfg, hist, r5);
            int32_t l_tok = -1;
            int l_idx = 99;
            const bool l_acc = s2.verify_leviathan_siblings(
                logits.data(), kVocab, cfg, hist, r6, nullptr, nullptr, nullptr, nullptr, 0, l_tok, l_idx);
            CHECK(!l_acc);
            CHECK(l_idx == -1);
            CHECK(l_tok == p_tok);
            CHECK(r5() == r6());

            std::mt19937_64 r7(rseed), r8(rseed);
            int32_t pt = -1, lt = -1;
            bool la = true;
            int li = 99;
            const bool up = s1.try_pick_from_topk(tk, kVocab, cfg, hist, r7, pt);
            const bool ul = s2.try_verify_leviathan_siblings_from_topk(
                tk, kVocab, cfg, hist, r8, nullptr, nullptr, nullptr, nullptr, 0, lt, la, li);
            CHECK(up == ul);
            if (up) {
                CHECK(!la);
                CHECK(li == -1);
                CHECK(lt == pt);
                CHECK(r7() == r8());
            }
        }
    }
}

void verify_tree16_invariants(const SoloResidualTree16Result& res, int max_nodes) {
    CHECK(res.valid);
    const PolyTreeSpec16& ts = res.tree;
    const int n = static_cast<int>(ts.n);
    CHECK(n >= 2 && n <= max_nodes && n <= 16);
    CHECK(ts.parent[0] == -1);
    CHECK(ts.depth[0] == 0);
    CHECK(ts.mask[0] == 1u);
    CHECK(ts.anc[0][0] == 0);
    CHECK(ts.max_branch_slot <= 7);

    int ch_cnt[16] = {};
    int children[16][16] = {};
    bool is_lin = true;
    for (int b = 1; b < n; ++b) {
        const int p = static_cast<int>(ts.parent[b]);
        CHECK(p >= 0 && p < b);
        CHECK(static_cast<int>(ts.depth[b]) == static_cast<int>(ts.depth[p]) + 1);
        if (p != b - 1) is_lin = false;
        children[p][ch_cnt[p]++] = b;
        CHECK(ts.mask[b] == static_cast<uint16_t>(ts.mask[p] | (1u << b)));
        const int dep = static_cast<int>(ts.depth[b]);
        for (int d = 0; d < dep; ++d) CHECK(ts.anc[b][d] == ts.anc[p][d]);
        CHECK(ts.anc[b][dep] == static_cast<uint8_t>(b));
        CHECK(ts.gdn_anc[b][0] == ((dep >= 3) ? static_cast<int8_t>(ts.anc[b][dep - 3]) : static_cast<int8_t>(dep - 3)));
        CHECK(ts.gdn_anc[b][1] == ((dep >= 2) ? static_cast<int8_t>(ts.anc[b][dep - 2]) : static_cast<int8_t>(dep - 2)));
        CHECK(ts.gdn_anc[b][2] == ((dep >= 1) ? static_cast<int8_t>(ts.anc[b][dep - 1]) : static_cast<int8_t>(dep - 1)));
        CHECK(ts.ple_anc[b][0] == ((dep >= 9) ? static_cast<int8_t>(ts.anc[b][dep - 9]) : static_cast<int8_t>(dep - 9)));
        CHECK(ts.ple_anc[b][1] == ((dep >= 6) ? static_cast<int8_t>(ts.anc[b][dep - 6]) : static_cast<int8_t>(dep - 6)));
        CHECK(ts.ple_anc[b][2] == ((dep >= 3) ? static_cast<int8_t>(ts.anc[b][dep - 3]) : static_cast<int8_t>(dep - 3)));
    }
    CHECK(ts.is_linear == static_cast<uint8_t>(is_lin ? 1 : 0));

    int expected_bslot = 0;
    for (int b = 0; b < n; ++b) {
        if (ch_cnt[b] >= 2) {
            CHECK(ts.branch_slot[b] == static_cast<int8_t>(expected_bslot));
            ++expected_bslot;
        } else {
            CHECK(ts.branch_slot[b] == static_cast<int8_t>(-1));
        }
        // Without-replacement sibling invariants: distinct tokens, exact support, earlier siblings excluded from q_j.
        for (int j = 0; j < ch_cnt[b]; ++j) {
            const int cb = children[b][j];
            const SoloTree16Proposal& prop = res.prop[cb];
            CHECK(prop.q_n >= 1 && prop.q_n <= 16);
            double qsum = 0.0;
            bool found_self = false;
            for (int k = 0; k < prop.q_n; ++k) {
                CHECK(prop.q_p[k] > 0.0f && std::isfinite(prop.q_p[k]));
                qsum += static_cast<double>(prop.q_p[k]);
                if (prop.q_ids[k] == res.tokens[cb]) found_self = true;
                for (int prev = 0; prev < j; ++prev) {
                    const int pb = children[b][prev];
                    CHECK(res.tokens[pb] != res.tokens[cb]);
                    CHECK(prop.q_ids[k] != res.tokens[pb]);
                }
            }
            CHECK(found_self);
            CHECK(std::fabs(qsum - 1.0) < 1e-4);
        }
    }
    CHECK(static_cast<int>(ts.max_branch_slot) == expected_bslot);
}

void test_dfs_order_preservation_and_tree_invariants() {
    // 1. Explicit non-monotonic probability order check: child 0 has LOWEST prob, child 2 has HIGHEST prob.
    int8_t raw_par[16] = {-1, 0, 0, 0, 1, 2};
    uint8_t raw_ch[16][16] = {};
    uint8_t raw_nch[16] = {};
    raw_ch[0][0] = 1; raw_ch[0][1] = 2; raw_ch[0][2] = 3; raw_nch[0] = 3;
    raw_ch[1][0] = 4; raw_nch[1] = 1;
    raw_ch[2][0] = 5; raw_nch[2] = 1;
    int32_t raw_tok[16] = {100, 10, 20, 30, 40, 50};
    float raw_prob[16] = {1.0f, 0.05f, 0.25f, 0.70f, 0.90f, 0.80f};
    SoloTree16Proposal raw_prop[16]{};
    for (int i = 1; i < 6; ++i) {
        raw_prop[i].q_ids[0] = raw_tok[i];
        raw_prop[i].q_p[0] = 1.0f;
        raw_prop[i].q_n = 1;
    }

    SoloResidualTree16Result out{};
    rebuild_solo_tree16_dfs_preserve_order(6, raw_par, raw_ch, raw_nch, raw_tok, raw_prob, raw_prop, out);
    CHECK(out.valid && out.tree.n == 6);
    // Expected DFS pre-order preserving chronological draw order: 0 -> 1 -> 4 -> 2 -> 5 -> 3
    const int32_t expect_toks[6] = {100, 10, 40, 20, 50, 30};
    for (int b = 0; b < 6; ++b) CHECK(out.tokens[b] == expect_toks[b]);
    // Root's children in ascending DFS index MUST be tokens {10, 20, 30} (exact draw order, NOT sorted by prob!).
    std::vector<int32_t> root_ch_toks;
    for (int b = 1; b < 6; ++b) {
        if (out.tree.parent[b] == 0) root_ch_toks.push_back(out.tokens[b]);
    }
    CHECK(root_ch_toks.size() == 3 && root_ch_toks[0] == 10 && root_ch_toks[1] == 20 && root_ch_toks[2] == 30);

    // 2. Sweep 500 generated trees across M in {8, 12, 16}, widths {2, 3, 4}, decays, temps, BF16 & Q4_0.
    SyntheticDf2Fixture fix_bf16, fix_q4;
    fix_bf16.init(0xAA11BB22ULL, 128, 256, 7, false, 1.0f, 0.0f);
    fix_q4.init(0xCC33DD44ULL, 128, 256, 7, true, 0.95f, 25.0f);
    const int max_ns[3] = {8, 12, 16};
    const int widths[3] = {2, 3, 4};
    const float decays[3] = {0.80f, 0.90f, 0.98f};
    const float temps[4] = {0.1f, 0.4f, 1.0f, 2.0f};
    for (int i = 0; i < 500; ++i) {
        const auto& f = (i & 1) ? fix_q4 : fix_bf16;
        const int mn = max_ns[i % 3];
        const int w = widths[(i / 3) % 3];
        const float dec = decays[(i / 9) % 3];
        const float temp = temps[(i / 27) % 4];
        SoloResidualTree16Result res{};
        const bool ok = build_solo_residual_tree16(
            f.view(), /*anchor=*/i % 128, mn, w, dec, temp, 0x12345ULL + i, static_cast<uint64_t>(i * 7), res);
        CHECK(ok);
        verify_tree16_invariants(res, mn);
    }
}

void test_bilinear_scorer_bf16_and_q4_parity() {
    for (const bool cb_q4 : {false, true}) {
        for (const float softcap : {0.0f, 30.0f}) {
            SyntheticDf2Fixture fix;
            fix.init(cb_q4 ? 0x55551111ULL : 0x66662222ULL, 64, 256, 5, cb_q4, 1.25f, softcap);
            // Inject invalid candidate IDs (-1 and vocab) into row 2
            fix.toptok[2 * 16 + 3] = -1;
            fix.toptok[2 * 16 + 11] = fix.vocab;
            const auto v = fix.view();

            for (int row = 0; row < fix.ndraft; ++row) {
                const int32_t prev = (row * 13 + 7) % fix.vocab;
                float got[16] = {};
                score_df2_bilinear_row(v, prev, row, got);

                // Independent reference scorer matching dflash2.metal's df2_score_candidates<Q4>
                std::vector<double> vp(static_cast<size_t>(fix.rank), 0.0);
                auto read_cb = [&](const void* cb_ptr, int tok, int k) -> double {
                    if (!cb_q4) {
                        const uint16_t u =
                            static_cast<const uint16_t*>(cb_ptr)[static_cast<size_t>(tok) * fix.rank + k];
                        uint32_t bits = static_cast<uint32_t>(u) << 16;
                        float f = 0.0f;
                        std::memcpy(&f, &bits, sizeof(f));
                        return static_cast<double>(f);
                    }
                    const size_t row_b = static_cast<size_t>(fix.rank >> 5) * 18u;
                    const uint8_t* r = static_cast<const uint8_t*>(cb_ptr) + static_cast<size_t>(tok) * row_b;
                    const uint8_t* blk = r + static_cast<size_t>(k >> 5) * 18u;
                    const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                    const double d = static_cast<double>(ref_f16_to_f32(d16));
                    const int j = k & 31;
                    const uint8_t byte = blk[2 + (j & 15)];
                    const int q = (j < 16) ? static_cast<int>(byte & 15u) : static_cast<int>(byte >> 4);
                    return static_cast<double>(q - 8) * d;
                };

                for (int k = 0; k < fix.rank; ++k) {
                    vp[static_cast<size_t>(k)] =
                        read_cb(v.pred_cb, prev, k) *
                        static_cast<double>(fix.hsel[static_cast<size_t>(row) * fix.rank + k]);
                }
                for (int j = 0; j < 16; ++j) {
                    const int32_t tok = fix.toptok[static_cast<size_t>(row) * 16u + j];
                    if (tok < 0 || tok >= fix.vocab) {
                        CHECK(std::isinf(got[j]) && got[j] < 0.0f);
                        continue;
                    }
                    double acc = 0.0;
                    for (int k = 0; k < fix.rank; ++k) acc += read_cb(v.succ_cb, tok, k) * vp[static_cast<size_t>(k)];
                    double ref = static_cast<double>(fix.topval[static_cast<size_t>(row) * 16u + j]) *
                                     static_cast<double>(fix.out_mult) +
                                 acc;
                    if (softcap > 0.0f) ref = static_cast<double>(softcap) * std::tanh(ref / static_cast<double>(softcap));
                    const double diff = std::fabs(static_cast<double>(got[j]) - ref);
                    CHECK(diff < 1e-4);
                }
            }
        }
    }
}

void test_env_parser_and_verify_walk_accounting() {
    // Env parser & default-OFF safety
    CHECK(parse_metal_tree_verify_env(nullptr) == SoloTree16Mode::kOff);
    CHECK(parse_metal_tree_verify_env("") == SoloTree16Mode::kOff);
    CHECK(parse_metal_tree_verify_env("   \t ") == SoloTree16Mode::kOff);
    CHECK(parse_metal_tree_verify_env("0") == SoloTree16Mode::kOff);
    CHECK(parse_metal_tree_verify_env("off") == SoloTree16Mode::kOff);
    CHECK(parse_metal_tree_verify_env("FALSE") == SoloTree16Mode::kOff);
    CHECK(parse_metal_tree_verify_env("garbage") == SoloTree16Mode::kOff);
    CHECK(parse_metal_tree_verify_env("3") == SoloTree16Mode::kOff);
    CHECK(parse_metal_tree_verify_env("very_long_invalid_value_123456") == SoloTree16Mode::kOff);

    CHECK(parse_metal_tree_verify_env("1") == SoloTree16Mode::kGreedyOnly);
    CHECK(parse_metal_tree_verify_env(" 1 ") == SoloTree16Mode::kGreedyOnly);
    CHECK(parse_metal_tree_verify_env("on") == SoloTree16Mode::kGreedyOnly);
    CHECK(parse_metal_tree_verify_env("TRUE") == SoloTree16Mode::kGreedyOnly);

    CHECK(parse_metal_tree_verify_env("2") == SoloTree16Mode::kResidual);
    CHECK(parse_metal_tree_verify_env(" 2\n") == SoloTree16Mode::kResidual);
    CHECK(parse_metal_tree_verify_env("residual") == SoloTree16Mode::kResidual);
    CHECK(parse_metal_tree_verify_env("RESIDUAL") == SoloTree16Mode::kResidual);
    CHECK(parse_metal_tree_verify_env("Leviathan") == SoloTree16Mode::kResidual);

    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kOff, nullptr) == 8);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kGreedyOnly, nullptr) == 8);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kGreedyOnly, "") == 8);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kResidual, nullptr) == 8);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kResidual, "") == 8);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kResidual, "8") == 8);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kResidual, "10") == 12);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kResidual, "12") == 12);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kResidual, "14") == 16);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kResidual, "16") == 16);
    CHECK(resolve_solo_tree16_max_nodes(SoloTree16Mode::kGreedyOnly, "16") == 16);

    // Tree walk helper: test non-contiguous branch path 0 -> 3 -> 4 (leaf!) in BOTH serve() and serve_batch() modes.
    // Tree topology (DFS):
    //   0 (tok=100) -> ch 1 (tok=101) -> ch 2 (tok=102)
    //               -> ch 3 (tok=201) -> ch 4 (tok=202)
    int8_t raw_par[16] = {-1, 0, 1, 0, 3};
    uint8_t raw_ch[16][16] = {};
    uint8_t raw_nch[16] = {};
    raw_ch[0][0] = 1; raw_ch[0][1] = 3; raw_nch[0] = 2;
    raw_ch[1][0] = 2; raw_nch[1] = 1;
    raw_ch[3][0] = 4; raw_nch[3] = 1;
    int32_t raw_tok[16] = {100, 101, 102, 201, 202};
    float raw_prob[16] = {1.0f, 0.5f, 0.5f, 0.5f, 0.5f};
    SoloTree16Proposal raw_prop[16]{};
    for (int i = 1; i < 5; ++i) {
        raw_prop[i].q_ids[0] = raw_tok[i];
        raw_prop[i].q_p[0] = 1.0f;
        raw_prop[i].q_n = 1;
    }
    SoloResidualTree16Result tr{};
    rebuild_solo_tree16_dfs_preserve_order(5, raw_par, raw_ch, raw_nch, raw_tok, raw_prob, raw_prop, tr);

    // serve() mode (emit_on_reject == false): accept child 1 at root (idx 3, tok 201), accept child 0 at 3 (idx 4, tok 202),
    // then leaf bonus at 4 (nc == 0) returns 999.
    {
        std::vector<int32_t> observed, emitted, kept_cb;
        const auto res = run_solo_residual_tree16_verify(
            tr, tr.tokens, 5, /*emit_on_reject=*/false,
            [](int32_t&) { return false; },
            [](int row, const int32_t* ch_tok, const int32_t* const*, const float* const*, const int*, int nc,
               int32_t& tok_out, int& acc_idx) -> bool {
                if (row == 0) {
                    CHECK(nc == 2 && ch_tok[0] == 101 && ch_tok[1] == 201);
                    tok_out = 201; acc_idx = 1; return true;
                }
                if (row == 3) {
                    CHECK(nc == 1 && ch_tok[0] == 202);
                    tok_out = 202; acc_idx = 0; return true;
                }
                CHECK(row == 4 && nc == 0);
                tok_out = 999; acc_idx = -1; return false;
            },
            [&](int32_t tk) { observed.push_back(tk); },
            [&](int32_t tk) { emitted.push_back(tk); return true; },
            [&](int32_t tk) { kept_cb.push_back(tk); });
        CHECK(res.more);
        CHECK(res.next_token == 999);
        CHECK(res.kept_n == 3 && res.right == 2);
        CHECK(res.cpath.idx[0] == 0 && res.cpath.idx[1] == 3 && res.cpath.idx[2] == 4);
        CHECK(res.acc_toks[0] == 100 && res.acc_toks[1] == 201 && res.acc_toks[2] == 202);
        CHECK(observed.size() == 3 && observed[0] == 201 && observed[1] == 202 && observed[2] == 999);
        CHECK(emitted.size() == 2 && emitted[0] == 201 && emitted[1] == 202);
        CHECK(kept_cb.size() == 2 && kept_cb[0] == 201 && kept_cb[1] == 202);
    }

    // serve_batch() mode (emit_on_reject == true) with accepted EOS on 2nd draft (tok 202 -> emit returns false).
    {
        std::vector<int32_t> observed, emitted, held_push;
        const auto res = run_solo_residual_tree16_verify(
            tr, tr.tokens, 5, /*emit_on_reject=*/true,
            [](int32_t&) { return false; },
            [](int row, const int32_t*, const int32_t* const*, const float* const*, const int*, int nc,
               int32_t& tok_out, int& acc_idx) -> bool {
                if (row == 0) { tok_out = 201; acc_idx = 1; return true; }
                CHECK(row == 3 && nc == 1);
                tok_out = 202; acc_idx = 0; return true;
            },
            [&](int32_t tk) { observed.push_back(tk); },
            [&](int32_t tk) { emitted.push_back(tk); return tk != 202; },
            [&](int32_t tk) { held_push.push_back(tk); });
        CHECK(!res.more);
        CHECK(res.next_token == 202);
        CHECK(res.right == 2);       // both accepted drafts counted in acc_step
        CHECK(res.kept_n == 2);      // terminal EOS NOT pushed to kept_n / cpath
        CHECK(res.cpath.idx[0] == 0 && res.cpath.idx[1] == 3);
        CHECK(held_push.size() == 1 && held_push[0] == 201);
        CHECK(emitted.size() == 2 && emitted[0] == 201 && emitted[1] == 202);
        CHECK(observed.size() == 2);
    }
}

void test_unified_planner_adaptive_and_sharp_bucket() {
    auto make_exact_dist_fixture = [](const std::vector<float>& probs) -> SyntheticDf2Fixture {
        SyntheticDf2Fixture fix;
        fix.init(0x77778888ULL, 128, 256, 7, false, 1.0f, 0.0f);
        std::fill(fix.hsel.begin(), fix.hsel.end(), 0.0f);
        for (int row = 0; row < fix.ndraft; ++row) {
            for (int j = 0; j < 16; ++j) {
                if (j < static_cast<int>(probs.size()) && probs[static_cast<size_t>(j)] > 0.0f) {
                    fix.toptok[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] = row * 16 + j;
                    fix.topval[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] =
                        std::log(probs[static_cast<size_t>(j)]);
                } else {
                    fix.toptok[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] = -1;
                    fix.topval[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] =
                        -std::numeric_limits<float>::infinity();
                }
            }
        }
        return fix;
    };

    // 1. Flat high-uncertainty [0.35, 0.30, 0.20, 0.15] across M in {8, 12, 16}:
    // unified marginal-gain planner automatically forks at root/shallow depth on all tiers.
    {
        const SyntheticDf2Fixture flat = make_exact_dist_fixture({0.35f, 0.30f, 0.20f, 0.15f});
        const auto view = flat.view();
        for (const int max_n : {8, 12, 16}) {
            for (int i = 0; i < 100; ++i) {
                SoloResidualTree16Result res{};
                const bool ok = build_solo_residual_tree16(
                    view, /*anchor=*/1, max_n, /*max_width=*/3, /*depth_decay=*/0.90f, /*draw_temp=*/1.0f,
                    0x51A00ULL + static_cast<uint64_t>(max_n), static_cast<uint64_t>(i), res);
                CHECK(ok && res.valid && static_cast<int>(res.tree.n) == max_n);
                CHECK(res.tree.max_branch_slot <= 7);
                CHECK(res.tree.is_linear == 0);
                verify_tree16_invariants(res, max_n);
            }
        }
    }

    // 2. High-confidence [0.96, 0.02, 0.01, 0.01] across M in {8, 12, 16}:
    // M=8 stays pure depth-7 linear spine whenever mode is drawn along spine (and dynamically forks on rare tail),
    // while M=12 & M=16 naturally fill the full depth-7 spine with zero spine starvation.
    {
        const SyntheticDf2Fixture sharp = make_exact_dist_fixture({0.96f, 0.02f, 0.01f, 0.01f});
        const auto view = sharp.view();
        int m8_linear_cnt = 0;
        int m8_forked_on_tail_cnt = 0;
        for (int i = 0; i < 200; ++i) {
            SoloResidualTree16Result res{};
            const bool ok = build_solo_residual_tree16(
                view, /*anchor=*/1, 8, /*max_width=*/3, /*depth_decay=*/0.90f, /*draw_temp=*/1.0f,
                0x99BB0ULL, static_cast<uint64_t>(i), res);
            CHECK(ok && res.valid && static_cast<int>(res.tree.n) == 8);
            verify_tree16_invariants(res, 8);
            if (res.tree.is_linear == 1) {
                CHECK(poly_tree16_max_depth(res.tree) == 7);
                ++m8_linear_cnt;
            } else {
                ++m8_forked_on_tail_cnt;
            }
        }
        CHECK(m8_linear_cnt >= 140);
        CHECK(m8_forked_on_tail_cnt >= 1);

        for (const int max_n : {12, 16}) {
            int depth7_cnt = 0;
            for (int i = 0; i < 100; ++i) {
                SoloResidualTree16Result res{};
                const bool ok = build_solo_residual_tree16(
                    view, /*anchor=*/1, max_n, /*max_width=*/3, /*depth_decay=*/0.90f, /*draw_temp=*/1.0f,
                    0x99CC0ULL + static_cast<uint64_t>(max_n), static_cast<uint64_t>(i), res);
                CHECK(ok && res.valid && static_cast<int>(res.tree.n) == max_n);
                CHECK(res.tree.max_branch_slot <= 7);
                verify_tree16_invariants(res, max_n);
                if (poly_tree16_max_depth(res.tree) == 7) ++depth7_cnt;
                // Whenever the first-child spine drew only 96% mode tokens (no tail surprises), M=12/16 MUST hit depth 7.
                bool spine_all_mode = true;
                for (int cur = 0;;) {
                    int fc = -1;
                    for (int b = cur + 1; b < static_cast<int>(res.tree.n); ++b) {
                        if (static_cast<int>(res.tree.parent[b]) == cur) {
                            fc = b;
                            break;
                        }
                    }
                    if (fc < 0) break;
                    if ((res.tokens[fc] % 16) != 0) {
                        spine_all_mode = false;
                        break;
                    }
                    cur = fc;
                }
                if (spine_all_mode) CHECK(poly_tree16_max_depth(res.tree) == 7);
            }
            CHECK(depth7_cnt >= (max_n == 12 ? 90 : 95));
        }
    }

    // 4. consume_solo_tree16_presubmit_draft forwards force_full_win (default false and explicit true).
    {
        struct FakeEngine {
            int block_drafts() const { return 4; }
            int32_t block_token(int i) const { return 100 + i; }
            float block_prob(int i) const { return 0.9f - 0.1f * static_cast<float>(i); }
        } eng;
        struct FakeGuesses {
            int calls = 0;
            bool last_prefetched = true;
            bool last_force_max = false;
            float last_conf_cut = -1.0f;
            int choose_block(const float*, int n, double, float conf_cut = 0.0f, bool prefetched = false,
                             bool force_max = false) {
                ++calls;
                last_conf_cut = conf_cut;
                last_prefetched = prefetched;
                last_force_max = force_max;
                return force_max ? n : 2;
            }
            bool wants(int) const { return true; }
            bool takes(int, float, double) const { return true; }
        } g;

        int32_t d_out[8] = {};
        float dp_out[8] = {};
        int dcut_sent = 0;
        bool did_draft = false;

        // Default 10-arg call passes force_full_win=false.
        const int n0 = consume_solo_tree16_presubmit_draft(eng, g, 4, 1.0, true, 0.25f, d_out, dp_out, dcut_sent,
                                                           did_draft);
        CHECK(n0 == 2 && dcut_sent == 2 && did_draft);
        CHECK(g.calls == 1 && !g.last_prefetched && !g.last_force_max && std::fabs(g.last_conf_cut - 0.25f) < 1e-6f);

        // Explicit 11-arg call with force_full_win=true forwards force_max=true.
        const int n1 = consume_solo_tree16_presubmit_draft(eng, g, 4, 1.0, true, 0.0f, d_out, dp_out, dcut_sent,
                                                           did_draft, /*force_full_win=*/true);
        CHECK(n1 == 4 && dcut_sent == 4 && did_draft);
        CHECK(g.calls == 2 && !g.last_prefetched && g.last_force_max && g.last_conf_cut == 0.0f);
    }

    // 3. Extreme sharp distribution (logit gap = 12.0, T = 0.6 -> unused_sum ~ 2e-9) still fills M=12 & M=16.
    {
        SyntheticDf2Fixture gap;
        gap.init(0x33445566ULL, 128, 256, 7, false, 1.0f, 0.0f);
        std::fill(gap.hsel.begin(), gap.hsel.end(), 0.0f);
        for (int row = 0; row < gap.ndraft; ++row) {
            gap.toptok[static_cast<size_t>(row) * 16u + 0u] = row * 16 + 0;
            gap.topval[static_cast<size_t>(row) * 16u + 0u] = 12.0f;
            for (int j = 1; j < 16; ++j) {
                gap.toptok[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] = row * 16 + j;
                gap.topval[static_cast<size_t>(row) * 16u + static_cast<size_t>(j)] =
                    -0.1f * static_cast<float>(j - 1);
            }
        }
        const auto view = gap.view();
        for (const int max_n : {12, 16}) {
            for (int i = 0; i < 50; ++i) {
                SoloResidualTree16Result res{};
                const bool ok = build_solo_residual_tree16(
                    view, /*anchor=*/1, max_n, /*max_width=*/3, /*depth_decay=*/0.90f, /*draw_temp=*/0.6f,
                    0x77CC0ULL + static_cast<uint64_t>(max_n), static_cast<uint64_t>(i), res);
                CHECK(ok && res.valid && static_cast<int>(res.tree.n) == max_n);
                CHECK(poly_tree16_max_depth(res.tree) == 7);
                for (int v = 1; v < static_cast<int>(res.tree.n); ++v) {
                    CHECK(res.prop[v].q_n >= 1);
                    double qsum = 0.0;
                    for (int k = 0; k < res.prop[v].q_n; ++k) {
                        CHECK(std::isfinite(res.prop[v].q_p[k]) && res.prop[v].q_p[k] > 0.0f);
                        qsum += static_cast<double>(res.prop[v].q_p[k]);
                    }
                    CHECK(qsum > 0.0 && std::isfinite(qsum));
                }
                verify_tree16_invariants(res, max_n);
            }
        }
    }
}

void test_bilinear_simd_edge_ranks_and_special_scales() {
    auto f16_ref = [](uint16_t h) -> float {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t frac = h & 0x03FFu;
        if (exp == 0u) {
            if (frac == 0u) {
                float f = 0.0f;
                std::memcpy(&f, &sign, sizeof(f));
                return f;
            }
            const float v = static_cast<float>(frac) * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
        const uint32_t bits = (exp == 31u) ? (sign | 0x7F800000u | (frac << 13))
                                           : (sign | ((exp + 112u) << 23) | (frac << 13));
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };
    const uint16_t scales[] = {0x0000u, 0x8000u, 0x0001u, 0x03FFu, 0x8001u, 0x3400u, 0xB400u, 0x3C00u, 0xBC00u};
    constexpr int kScales = static_cast<int>(sizeof(scales) / sizeof(scales[0]));
    std::mt19937 rng(0x50101627u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);

    for (const int rank : {32, 64, 128, 256, 512, 1024}) {
        constexpr int kVocab = 20;
        const int nb = rank >> 5;
        const size_t rb = static_cast<size_t>(nb) * 18u;
        std::vector<float> hsel(static_cast<size_t>(rank));
        for (float& x : hsel) x = dist(rng);
        std::vector<float> topval(16);
        std::vector<int32_t> toptok(16);
        for (int j = 0; j < 16; ++j) {
            topval[static_cast<size_t>(j)] = dist(rng) * 2.0f;
            if (j == 0) toptok[static_cast<size_t>(j)] = -1;
            else if (j == 15) toptok[static_cast<size_t>(j)] = kVocab;
            else toptok[static_cast<size_t>(j)] = (j * 7 + 3) % kVocab;
        }

        // Q4_0 special FP16 scales
        std::vector<uint8_t> pq4(static_cast<size_t>(kVocab) * rb);
        std::vector<uint8_t> sq4(static_cast<size_t>(kVocab) * rb);
        for (int v = 0; v < kVocab; ++v) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* pb = pq4.data() + static_cast<size_t>(v) * rb + static_cast<size_t>(b) * 18u;
                uint8_t* sb = sq4.data() + static_cast<size_t>(v) * rb + static_cast<size_t>(b) * 18u;
                const uint16_t pd = scales[(v + b) % kScales];
                const uint16_t sd = scales[(v * 3 + b + 1) % kScales];
                pb[0] = static_cast<uint8_t>(pd & 0xFFu);
                pb[1] = static_cast<uint8_t>(pd >> 8);
                sb[0] = static_cast<uint8_t>(sd & 0xFFu);
                sb[1] = static_cast<uint8_t>(sd >> 8);
                for (int e = 0; e < 16; ++e) {
                    pb[2 + e] = static_cast<uint8_t>(bdist(rng));
                    sb[2 + e] = static_cast<uint8_t>(bdist(rng));
                }
            }
        }
        DFlash2Drafter::SoloDf2SelectorView vq{};
        vq.hsel = hsel.data();
        vq.topval = topval.data();
        vq.toptok = toptok.data();
        vq.pred_cb = pq4.data();
        vq.succ_cb = sq4.data();
        vq.cb_q4 = true;
        vq.rank = rank;
        vq.ndraft = 1;
        vq.vocab_size = kVocab;
        vq.out_mult = 1.15f;
        vq.softcap = 25.0f;
        float got_q[16];
        score_df2_bilinear_row(vq, 4, 0, got_q);
        CHECK(!std::isfinite(got_q[0]) && got_q[0] < 0.0f);
        CHECK(!std::isfinite(got_q[15]) && got_q[15] < 0.0f);
        for (int j = 1; j < 15; ++j) {
            const int t = toptok[static_cast<size_t>(j)];
            double dot = 0.0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* pb = pq4.data() + static_cast<size_t>(4) * rb + static_cast<size_t>(b) * 18u;
                const uint8_t* sb = sq4.data() + static_cast<size_t>(t) * rb + static_cast<size_t>(b) * 18u;
                const double dp = f16_ref(static_cast<uint16_t>(pb[0] | (pb[1] << 8)));
                const double ds = f16_ref(static_cast<uint16_t>(sb[0] | (sb[1] << 8)));
                for (int e = 0; e < 16; ++e) {
                    const double vp0 = static_cast<double>(static_cast<int>(pb[2 + e] & 0x0Fu) - 8) * dp *
                                       static_cast<double>(hsel[static_cast<size_t>((b << 5) + e)]);
                    const double vp1 = static_cast<double>(static_cast<int>(pb[2 + e] >> 4) - 8) * dp *
                                       static_cast<double>(hsel[static_cast<size_t>((b << 5) + 16 + e)]);
                    dot += static_cast<double>(static_cast<int>(sb[2 + e] & 0x0Fu) - 8) * ds * vp0;
                    dot += static_cast<double>(static_cast<int>(sb[2 + e] >> 4) - 8) * ds * vp1;
                }
            }
            const double ref = 25.0 * std::tanh((static_cast<double>(topval[static_cast<size_t>(j)]) * 1.15 + dot) / 25.0);
            CHECK(std::fabs(static_cast<double>(got_q[j]) - ref) < 1e-4);
        }

        // BF16 all aligned ranks up to 1024
        SyntheticDf2Fixture bf;
        bf.init(0x99887766ULL + static_cast<uint64_t>(rank), kVocab, rank, 1, false, 0.9f, 30.0f);
        auto vb = bf.view();
        float got_b[16];
        score_df2_bilinear_row(vb, 5, 0, got_b);
        for (int j = 0; j < 16; ++j) {
            const int32_t t = vb.toptok[j];
            if (t < 0 || t >= kVocab) {
                CHECK(!std::isfinite(got_b[j]) && got_b[j] < 0.0f);
                continue;
            }
            double dot = 0.0;
            for (int k = 0; k < rank; ++k) {
                uint32_t up = static_cast<uint32_t>(bf.pred_bf16[static_cast<size_t>(5 * rank + k)]) << 16;
                uint32_t us = static_cast<uint32_t>(bf.succ_bf16[static_cast<size_t>(t * rank + k)]) << 16;
                float fp = 0.0f, fs = 0.0f;
                std::memcpy(&fp, &up, sizeof(fp));
                std::memcpy(&fs, &us, sizeof(fs));
                dot += static_cast<double>(fs) * (static_cast<double>(fp) * static_cast<double>(vb.hsel[k]));
            }
            const double ref = 30.0 * std::tanh((static_cast<double>(vb.topval[j]) * 0.9 + dot) / 30.0);
            CHECK(std::fabs(static_cast<double>(got_b[j]) - ref) < 1e-4);
        }
    }
}

void test_t2_presubmit_helpers_and_dispatch() {
    struct FakeT2Engine {
        bool can_arm = true;
        int cap = 8;
        int block_cap = 8;
        bool can_verify = true;
        SoloTree16T2Status next_status = SoloTree16T2Status::kVerified;
        int calls = 0;
        SoloTree16T2Input last_in{};

        bool can_arm_solo_tree16_presubmit() const { return can_arm; }
        int tree16_window_cap() const { return cap; }
        int draft_block_cap() const { return block_cap; }
        bool can_tree16_verify(int t) const { return can_verify && t >= 2 && t <= cap; }

        SoloTree16T2Status try_solo_tree16_t2_presubmit_step(
            const SoloTree16T2Input& in, int32_t* out_w, float* out_probs,
            PolyTreeSpec16* out_tree, SoloResidualTree16Result* out_res_tree) {
            ++calls;
            last_in = in;
            if (next_status == SoloTree16T2Status::kVerified) {
                if (out_tree) {
                    int8_t par[16] = {};
                    par[0] = -1;
                    for (int b = 1; b < in.t; ++b) par[b] = static_cast<int8_t>((b - 1) / 2);
                    rebuild_poly_tree16_dfs(par, in.t, out_tree);
                }
                if (out_w) {
                    out_w[0] = in.anchor;
                    for (int b = 1; b < in.t; ++b) out_w[b] = 1000 + b;
                }
                if (out_probs) {
                    out_probs[0] = 1.0f;
                    for (int b = 1; b < in.t; ++b) out_probs[b] = 0.90f - 0.05f * static_cast<float>(b - 1);
                }
                if (out_res_tree && in.mode == 1) out_res_tree->valid = true;
            }
            return next_status;
        }
    };

    struct FakeGuesses {
        bool seeded = false;
        int choose_calls = 0;
        int takes_calls = 0;
        double last_first_ask_ms = -1.0;

        bool has_ask_ms() const { return seeded; }
        int choose_block(const float*, int n, double ask_ms, float) {
            ++choose_calls;
            last_first_ask_ms = ask_ms;
            if (ask_ms > 0.0) seeded = true;
            return n;
        }
        bool wants(int) const { return true; }
        bool takes(int idx, float, double ask_ms) {
            ++takes_calls;
            if (idx == 0) {
                last_first_ask_ms = ask_ms;
                if (ask_ms > 0.0) seeded = true;
            }
            return true;
        }
    };

    auto make_res_sampling = []() {
        Sampling s{};
        s.temperature = 0.6f;
        s.top_k = 20;
        s.top_p = 0.95f;
        s.min_p = 0.02f;
        return s;
    };

    const std::vector<int32_t> eos = {2};
    int32_t w[16] = {}, d[16] = {};
    float dp[16] = {};
    PolyTreeSpec16 tree{};
    SoloResidualTree16Result res_tree{};

    // 1. kNotEligible guards: zero calls, zero RNG consumption across keep_logits (grammar != nullptr even when
    //    !grammar->active()), penalty, logit_bias, avail_new <= t, avail_ctx < t + draft_block_cap, can_arm=false,
    //    and engine-side kNotEligible with seed_from_rng_if_zero=true.
    {
        auto check_not_eligible = [&](FakeT2Engine& eng, const Sampling& s, int64_t avail_new, int64_t avail_ctx,
                                      bool keep_logits, bool seed_from_rng) {
            FakeGuesses g{};
            std::mt19937_64 rng(0x11223344ULL);
            const std::mt19937_64 rng_before = rng;
            int dcut_sent = 7;
            int use_t = 1;
            const PolyTreeSpec16* active_t16 = nullptr;
            bool use_res = false;
            bool t2_verified = false;
            bool use_ps_eff = true;
            const int calls_before = eng.calls;
            const auto st = dispatch_solo_tree16_t2_presubmit(
                eng, g, /*want_res_tree16=*/true, /*use_topk_avail=*/true, /*allow_greedy=*/false,
                /*anchor=*/42, s, avail_new, avail_ctx, /*tb_max_win=*/16, eos, rng,
                /*draw_temp_explicit=*/false, /*draw_temp_scale=*/1.0f, /*fixed_seed=*/0,
                seed_from_rng, /*draft_pos=*/64, /*round_ctr=*/3, keep_logits, /*use_dcut=*/false, 0.0f,
                w, d, dp, tree, res_tree, dcut_sent, use_t, active_t16, use_res, t2_verified, use_ps_eff);
            CHECK(st == SoloTree16T2Status::kNotEligible);
            CHECK(rng == rng_before);
            CHECK(!t2_verified && use_ps_eff && active_t16 == nullptr && dcut_sent == 7);
            CHECK(g.choose_calls == 0 && g.takes_calls == 0);
            if (eng.next_status != SoloTree16T2Status::kNotEligible) CHECK(eng.calls == calls_before);
        };

        FakeT2Engine eng{};
        // (a) keep_logits == true (e.g. grammar != nullptr even while !grammar->active())
        check_not_eligible(eng, make_res_sampling(), 64, 128, /*keep_logits=*/true, /*seed_from_rng=*/true);
        // (b) repetition penalty enabled
        {
            Sampling sp = make_res_sampling();
            sp.penalty_last_n = 64;
            sp.penalty_repeat = 1.1f;
            check_not_eligible(eng, sp, 64, 128, false, true);
        }
        // (c) logit_bias non-empty
        {
            Sampling sb = make_res_sampling();
            sb.logit_bias.emplace_back(10, -100.0f);
            check_not_eligible(eng, sb, 64, 128, false, true);
        }
        // (d) avail_new <= t (8 <= 8)
        check_not_eligible(eng, make_res_sampling(), 8, 128, false, true);
        // (e) avail_ctx < t + draft_block_cap (15 < 8 + 8)
        check_not_eligible(eng, make_res_sampling(), 64, 15, false, true);
        // (f) can_arm == false
        eng.can_arm = false;
        check_not_eligible(eng, make_res_sampling(), 64, 128, false, true);
        // (g) engine itself rejects (e.g. uncached graph / slice escalation) with seed_from_rng_if_zero=true
        eng.can_arm = true;
        eng.next_status = SoloTree16T2Status::kNotEligible;
        check_not_eligible(eng, make_res_sampling(), 64, 128, false, true);
        CHECK(eng.calls == 1);
    }

    // 2. kVerified with seed_from_rng_if_zero=true: verifies 0.05ms Guesses seed on !has_ask_ms(), 0.0ms on
    //    subsequent verified round, exact post-seed RNG snapshot for u_hi/u_lo, dcut_sent cleared to 0, and
    //    w/d/dp/active_tree16/use_res_tree16 outputs across both use_dcut=false and use_dcut=true.
    for (int dcut_mode = 0; dcut_mode < 2; ++dcut_mode) {
        const bool use_dcut = (dcut_mode == 1);
        FakeT2Engine eng{};
        FakeGuesses g{};
        std::mt19937_64 rng(0xABCDEF01ULL + static_cast<uint64_t>(dcut_mode));
        std::mt19937_64 rng_ref = rng;
        const uint64_t exp_seed = rng_ref();
        std::mt19937_64 rng_snap_ref = rng_ref;
        const double exp_u0 = std::generate_canonical<double, 53>(rng_snap_ref);
        const float exp_u0_hi = static_cast<float>(exp_u0);
        const float exp_u0_lo = static_cast<float>(exp_u0 - static_cast<double>(exp_u0_hi));

        int dcut_sent = 5;
        int use_t = 1;
        const PolyTreeSpec16* active_t16 = nullptr;
        bool use_res = false;
        bool t2_verified = false;
        bool use_ps_eff = true;
        dflash2_draw_context().valid = true;

        const auto st1 = dispatch_solo_tree16_t2_presubmit(
            eng, g, /*want_res_tree16=*/true, /*use_topk_avail=*/true, /*allow_greedy=*/false,
            /*anchor=*/77, make_res_sampling(), /*avail_new=*/64, /*avail_ctx=*/128, /*tb_max_win=*/16, eos, rng,
            /*draw_temp_explicit=*/false, /*draw_temp_scale=*/1.0f, /*fixed_seed=*/0,
            /*seed_from_rng_if_zero=*/true, /*draft_pos=*/100, /*round_ctr=*/2, /*keep_logits=*/false,
            use_dcut, 0.0f, w, d, dp, tree, res_tree, dcut_sent, use_t, active_t16, use_res,
            t2_verified, use_ps_eff);
        CHECK(st1 == SoloTree16T2Status::kVerified);
        CHECK(t2_verified && use_ps_eff && use_t == 8 && active_t16 == &tree && use_res);
        CHECK(dcut_sent == 0 && !dflash2_draw_context().valid);
        CHECK(eng.last_in.res_draw_seed == exp_seed);
        CHECK(eng.last_in.u_hi[0] == exp_u0_hi && eng.last_in.u_lo[0] == exp_u0_lo);
        CHECK(rng == rng_ref);  // advanced by exact 1 seed draw (verify consumes rng_draws later)
        CHECK(g.has_ask_ms() && std::fabs(g.last_first_ask_ms - 0.05) < 1e-9);
        CHECK(w[0] == 77 && d[0] == 1001 && std::fabs(dp[0] - 0.90f) < 1e-6f);

        // Second kVerified step: already seeded -> passes 0.0ms (does not re-inject 0.05ms).
        dcut_sent = 3;
        t2_verified = false;
        const auto st2 = dispatch_solo_tree16_t2_presubmit(
            eng, g, /*want_res_tree16=*/true, /*use_topk_avail=*/true, /*allow_greedy=*/false,
            /*anchor=*/78, make_res_sampling(), 64, 128, 16, eos, rng,
            false, 1.0f, /*fixed_seed=*/999, /*seed_from_rng_if_zero=*/true, 104, 3, false,
            use_dcut, 0.0f, w, d, dp, tree, res_tree, dcut_sent, use_t, active_t16, use_res,
            t2_verified, use_ps_eff);
        CHECK(st2 == SoloTree16T2Status::kVerified && t2_verified && dcut_sent == 0);
        CHECK(eng.last_in.res_draw_seed == 999);
        CHECK(std::fabs(g.last_first_ask_ms - 0.0) < 1e-12);
    }

    // 3. kStageFallbackRetry: disables use_presubmit_draft_eff, leaves t2_verified=false, does not touch Guesses,
    //    and advances rng by 1 draw when seed_from_rng_if_zero=true & fixed_seed=0.
    {
        FakeT2Engine eng{};
        eng.next_status = SoloTree16T2Status::kStageFallbackRetry;
        FakeGuesses g{};
        std::mt19937_64 rng(0x55AA1234ULL);
        std::mt19937_64 rng_ref = rng;
        const uint64_t exp_seed = rng_ref();
        int dcut_sent = 4;
        int use_t = 1;
        const PolyTreeSpec16* active_t16 = nullptr;
        bool use_res = false;
        bool t2_verified = false;
        bool use_ps_eff = true;

        const auto st = dispatch_solo_tree16_t2_presubmit(
            eng, g, /*want_res_tree16=*/true, /*use_topk_avail=*/true, /*allow_greedy=*/false,
            /*anchor=*/55, make_res_sampling(), 64, 128, 16, eos, rng,
            false, 1.0f, /*fixed_seed=*/0, /*seed_from_rng_if_zero=*/true, 200, 5, false,
            false, 0.0f, w, d, dp, tree, res_tree, dcut_sent, use_t, active_t16, use_res,
            t2_verified, use_ps_eff);
        CHECK(st == SoloTree16T2Status::kStageFallbackRetry);
        CHECK(!t2_verified && !use_ps_eff && active_t16 == nullptr && dcut_sent == 4);
        CHECK(eng.last_in.res_draw_seed == exp_seed && rng == rng_ref);
        CHECK(g.choose_calls == 0 && g.takes_calls == 0 && !g.has_ask_ms());
    }
}

}  // namespace

int main() {
    std::printf("solo_tree16_leviathan_test: running...\n");
    test_exact_rational_tvd_zero();
    std::printf("  [1/9] exact rational TVD == 0/1 proof: done (fails=%d)\n", g_fail);
    test_monte_carlo_chi2_and_topk_bit_identity();
    std::printf("  [2/9] 40k Monte Carlo chi^2 & TopKRow bit-identity (M=8/12/16 + tail5): done (fails=%d)\n", g_fail);
    test_single_child_and_leaf_equivalence();
    std::printf("  [3/9] single-child & leaf equivalence: done (fails=%d)\n", g_fail);
    test_dfs_order_preservation_and_tree_invariants();
    std::printf("  [4/9] DFS chronological order & PolyTreeSpec16 invariants: done (fails=%d)\n", g_fail);
    test_bilinear_scorer_bf16_and_q4_parity();
    std::printf("  [5/9] bilinear scorer BF16 & Q4_0 parity: done (fails=%d)\n", g_fail);
    test_env_parser_and_verify_walk_accounting();
    std::printf("  [6/9] env parser, default-OFF safety & verify-walk accounting: done (fails=%d)\n", g_fail);
    test_unified_planner_adaptive_and_sharp_bucket();
    std::printf("  [7/9] unified planner (M=8/12/16 high-conf & uncertain) & sharp 1e-9 bucket fill: done (fails=%d)\n", g_fail);
    test_bilinear_simd_edge_ranks_and_special_scales();
    std::printf("  [8/9] SIMD edge ranks (32..1024), OOB prefetch & special FP16 scales: done (fails=%d)\n", g_fail);
    test_t2_presubmit_helpers_and_dispatch();
    std::printf("  [9/9] T2 pre-submit helpers, grammar/RNG eligibility & Guesses seed: done (fails=%d)\n", g_fail);

    if (g_fail > 0) {
        std::fprintf(stderr, "solo_tree16_leviathan_test: FAILED (%d failure(s))\n", g_fail);
        return 1;
    }
    std::printf("solo_tree16_leviathan_test: ALL TESTS PASSED\n");
    return 0;
}
