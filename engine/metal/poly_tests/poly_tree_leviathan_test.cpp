// metal/poly_tests/poly_tree_leviathan_test.cpp - Pure C++20 unit tests for adaptive cross-lane
// PolyTreeSpec16 without-replacement residual Tree-Leviathan (exact portable 128-bit TVD==0/1 proof +
// negative control, slot_budget=4 filtration exactness proof + 200K MC, T=0.6 200K Monte Carlo
// chi-squared, BF16/Q4_0 bilinear parity, cross-lane R<=48 planner invariants, Sampler top-k/full
// siblings + grammar, and env quad-state parser).
#define STRATA_POLY_SAMPLER_STANDALONE 1
#include "sampler.hpp"
#include "tree_leviathan.hpp"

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

namespace {

using namespace strata::poly;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// ---------------------------------------------------------------------------
// 1. Portable exact 128-bit rational arithmetic for TVD == 0/1 proofs (MSVC + GCC + Clang)
// ---------------------------------------------------------------------------
struct U128 {
    uint64_t hi = 0;
    uint64_t lo = 0;

    bool is_zero() const noexcept { return hi == 0 && lo == 0; }
};

inline int u128_cmp(U128 a, U128 b) noexcept {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;
    return 0;
}

inline U128 u128_add(U128 a, U128 b) noexcept {
    const uint64_t lo = a.lo + b.lo;
    const uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
    return {a.hi + b.hi + carry, lo};
}

inline U128 u128_sub(U128 a, U128 b) noexcept {
    const uint64_t lo = a.lo - b.lo;
    const uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    return {a.hi - b.hi - borrow, lo};
}

inline U128 u128_mul(U128 a, U128 b) noexcept {
    const uint64_t al = a.lo & 0xFFFFFFFFULL;
    const uint64_t ah = a.lo >> 32;
    const uint64_t bl = b.lo & 0xFFFFFFFFULL;
    const uint64_t bh = b.lo >> 32;
    const uint64_t p0 = al * bl;
    const uint64_t p1 = al * bh;
    const uint64_t p2 = ah * bl;
    const uint64_t p3 = ah * bh;
    const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    const uint64_t lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    const uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32) + a.lo * b.hi + a.hi * b.lo;
    return {hi, lo};
}

inline void u128_divmod(U128 a, U128 b, U128& q, U128& r) noexcept {
    q = {0, 0};
    r = {0, 0};
    if (b.is_zero()) return;
    for (int i = 127; i >= 0; --i) {
        const uint64_t bit = (i >= 64) ? ((a.hi >> (i - 64)) & 1ULL) : ((a.lo >> i) & 1ULL);
        r.hi = (r.hi << 1) | (r.lo >> 63);
        r.lo = (r.lo << 1) | bit;
        if (u128_cmp(r, b) >= 0) {
            r = u128_sub(r, b);
            if (i >= 64) q.hi |= (1ULL << (i - 64));
            else q.lo |= (1ULL << i);
        }
    }
}

inline U128 u128_gcd(U128 a, U128 b) noexcept {
    while (!b.is_zero()) {
        U128 q{}, r{};
        u128_divmod(a, b, q, r);
        a = b;
        b = r;
    }
    return a.is_zero() ? U128{0, 1} : a;
}

inline double u128_to_double(U128 a) noexcept {
    return static_cast<double>(a.hi) * 18446744073709551616.0 + static_cast<double>(a.lo);
}

struct Int128 {
    U128 mag{};
    bool neg = false;

    Int128() = default;
    Int128(int64_t v) noexcept {
        if (v < 0) {
            neg = true;
            mag = {0, static_cast<uint64_t>(-(v + 1)) + 1ULL};
        } else {
            neg = false;
            mag = {0, static_cast<uint64_t>(v)};
        }
    }
    Int128(U128 m, bool n) noexcept : mag(m), neg(m.is_zero() ? false : n) {}

    bool is_zero() const noexcept { return mag.is_zero(); }
    Int128 operator-() const noexcept { return Int128(mag, !neg); }

    Int128 operator+(const Int128& o) const noexcept {
        if (neg == o.neg) return Int128(u128_add(mag, o.mag), neg);
        const int c = u128_cmp(mag, o.mag);
        if (c == 0) return Int128(0);
        if (c > 0) return Int128(u128_sub(mag, o.mag), neg);
        return Int128(u128_sub(o.mag, mag), o.neg);
    }
    Int128 operator-(const Int128& o) const noexcept { return *this + (-o); }
    Int128 operator*(const Int128& o) const noexcept {
        return Int128(u128_mul(mag, o.mag), neg != o.neg);
    }
    Int128 operator/(const Int128& o) const noexcept {
        U128 q{}, r{};
        u128_divmod(mag, o.mag, q, r);
        return Int128(q, neg != o.neg);
    }
    Int128 operator%(const Int128& o) const noexcept {
        U128 q{}, r{};
        u128_divmod(mag, o.mag, q, r);
        return Int128(r, neg);
    }

    bool operator==(const Int128& o) const noexcept {
        return neg == o.neg && mag.hi == o.mag.hi && mag.lo == o.mag.lo;
    }
    bool operator!=(const Int128& o) const noexcept { return !(*this == o); }
    bool operator<(const Int128& o) const noexcept {
        if (neg != o.neg) return neg;
        const int c = u128_cmp(mag, o.mag);
        return neg ? (c > 0) : (c < 0);
    }
    bool operator>(const Int128& o) const noexcept { return o < *this; }
    bool operator<=(const Int128& o) const noexcept { return !(o < *this); }
    bool operator>=(const Int128& o) const noexcept { return !(*this < o); }

    double to_double() const noexcept {
        const double v = u128_to_double(mag);
        return neg ? -v : v;
    }
};

inline Int128 abs128(Int128 x) noexcept { return Int128(x.mag, false); }
inline Int128 gcd128(Int128 a, Int128 b) noexcept { return Int128(u128_gcd(a.mag, b.mag), false); }

struct Rat {
    Int128 num = 0;
    Int128 den = 1;

    Rat() = default;
    Rat(int64_t n) : num(n), den(1) {}
    Rat(Int128 n, Int128 d) {
        if (d.neg) {
            n = -n;
            d = -d;
        }
        if (n.is_zero()) {
            num = 0;
            den = 1;
        } else {
            const Int128 g = gcd128(n, d);
            num = n / g;
            den = d / g;
        }
    }

    Rat operator+(const Rat& o) const noexcept { return Rat(num * o.den + o.num * den, den * o.den); }
    Rat operator-(const Rat& o) const noexcept { return Rat(num * o.den - o.num * den, den * o.den); }
    Rat operator*(const Rat& o) const noexcept {
        if (num.is_zero() || o.num.is_zero()) return Rat(0);
        const Int128 g1 = gcd128(num, o.den);
        const Int128 g2 = gcd128(o.num, den);
        return Rat((num / g1) * (o.num / g2), (den / g2) * (o.den / g1));
    }
    Rat operator/(const Rat& o) const noexcept {
        if (num.is_zero()) return Rat(0);
        const Int128 g1 = gcd128(num, o.num);
        const Int128 g2 = gcd128(o.den, den);
        return Rat((num / g1) * (o.den / g2), (den / g2) * (o.num / g1));
    }
    bool operator==(const Rat& o) const noexcept { return num == o.num && den == o.den; }
    bool operator!=(const Rat& o) const noexcept { return !(*this == o); }
    bool operator<(const Rat& o) const noexcept { return num * o.den < o.num * den; }
    bool operator>(const Rat& o) const noexcept { return o < *this; }
    bool operator<=(const Rat& o) const noexcept { return !(o < *this); }
    bool operator>=(const Rat& o) const noexcept { return !(*this < o); }

    double to_double() const noexcept { return num.to_double() / den.to_double(); }
};

inline Rat rat_max(const Rat& a, const Rat& b) noexcept { return a < b ? b : a; }
inline Rat rat_min(const Rat& a, const Rat& b) noexcept { return a < b ? a : b; }
inline Rat rat_abs_diff(const Rat& a, const Rat& b) noexcept { return a < b ? (b - a) : (a - b); }

// Exact distribution over tokens 0..V-1 returned by verify_residual_siblings_dist
// given fixed ordered siblings `sib_toks[0..K-1]` and their proposal distributions `sib_q[0..K-1]`.
struct ExactSibOutcome {
    std::vector<Rat> accept_prob;   // [K]: P(accept sibling m)
    std::vector<Rat> reject_dist;   // [V]: P(reject all & emit token x)
    std::vector<Rat> total_dist;    // [V]: P(emit token x)
};

ExactSibOutcome eval_residual_siblings_exact(const std::vector<Rat>& target_p,
                                             const std::vector<int>& sib_toks,
                                             const std::vector<std::vector<Rat>>& sib_q) {
    const size_t V = target_p.size();
    const size_t K = sib_toks.size();
    ExactSibOutcome out;
    out.accept_prob.assign(K, Rat(0));
    out.reject_dist.assign(V, Rat(0));
    out.total_dist.assign(V, Rat(0));

    std::vector<Rat> cur_p = target_p;
    Rat surv(1);
    for (size_t m = 0; m < K; ++m) {
        const int d = sib_toks[m];
        const Rat pd = cur_p[(size_t) d];
        const Rat qd = sib_q[m][(size_t) d];
        Rat acc_cond(0);
        if (qd > Rat(0) && pd > Rat(0)) {
            acc_cond = (pd >= qd) ? Rat(1) : (pd / qd);
        }
        const Rat acc_joint = surv * acc_cond;
        out.accept_prob[m] = acc_joint;
        out.total_dist[(size_t) d] = out.total_dist[(size_t) d] + acc_joint;

        surv = surv * (Rat(1) - acc_cond);
        if (surv == Rat(0)) break;

        std::vector<Rat> r(V, Rat(0));
        Rat z(0);
        for (size_t x = 0; x < V; ++x) {
            r[x] = rat_max(Rat(0), cur_p[x] - sib_q[m][x]);
            z = z + r[x];
        }
        if (z > Rat(0)) {
            for (size_t x = 0; x < V; ++x) cur_p[x] = r[x] / z;
        } else {
            break;
        }
    }
    if (surv > Rat(0)) {
        for (size_t x = 0; x < V; ++x) {
            const Rat add = surv * cur_p[x];
            out.reject_dist[x] = out.reject_dist[x] + add;
            out.total_dist[x] = out.total_dist[x] + add;
        }
    }
    return out;
}

// Compute WoR conditional distribution q(x | excluded). Returns false if remaining mass == 0.
bool make_wor_rat(const std::vector<Rat>& base_q, const std::vector<int>& excl, std::vector<Rat>& out_q) {
    const size_t V = base_q.size();
    out_q.assign(V, Rat(0));
    Rat sum(0);
    for (size_t x = 0; x < V; ++x) {
        bool skip = false;
        for (int e : excl) {
            if ((int) x == e) {
                skip = true;
                break;
            }
        }
        if (!skip) sum = sum + base_q[x];
    }
    if (sum == Rat(0)) return false;
    for (size_t x = 0; x < V; ++x) {
        bool skip = false;
        for (int e : excl) {
            if ((int) x == e) {
                skip = true;
                break;
            }
        }
        if (!skip) out_q[x] = base_q[x] / sum;
    }
    return true;
}

Rat compute_tvd(const std::vector<Rat>& a, const std::vector<Rat>& b) {
    Rat sum(0);
    for (size_t i = 0; i < a.size(); ++i) sum = sum + rat_abs_diff(a[i], b[i]);
    return sum * Rat(1, 2);
}

// Enumerate all K-sibling WoR draft sequences from base_q, verify exact marginal TVD == 0/1.
Rat exact_wor_marginal_tvd(const std::vector<Rat>& p, const std::vector<Rat>& q0, int max_k) {
    const size_t V = p.size();
    std::vector<Rat> marg(V, Rat(0));

    auto dfs = [&](auto&& self, int step, Rat path_prob,
                   std::vector<int>& sib_toks, std::vector<std::vector<Rat>>& sib_qs) -> void {
        if (step == max_k) {
            const auto res = eval_residual_siblings_exact(p, sib_toks, sib_qs);
            for (size_t x = 0; x < V; ++x) marg[x] = marg[x] + path_prob * res.total_dist[x];
            return;
        }
        std::vector<Rat> q_cur;
        if (!make_wor_rat(q0, sib_toks, q_cur)) {
            // Remaining mass is 0 -> no further sibling added, verify current siblings.
            const auto res = eval_residual_siblings_exact(p, sib_toks, sib_qs);
            for (size_t x = 0; x < V; ++x) marg[x] = marg[x] + path_prob * res.total_dist[x];
            return;
        }
        for (size_t d = 0; d < V; ++d) {
            if (q_cur[d] == Rat(0)) continue;
            sib_toks.push_back((int) d);
            sib_qs.push_back(q_cur);
            self(self, step + 1, path_prob * q_cur[d], sib_toks, sib_qs);
            sib_toks.pop_back();
            sib_qs.pop_back();
        }
    };

    std::vector<int> st;
    std::vector<std::vector<Rat>> sq;
    dfs(dfs, 0, Rat(1), st, sq);
    return compute_tvd(marg, p);
}

void test_exact_rational_tvd_zero() {
    // Portable Int128 sanity check (>64-bit product, division, modulo, signed ops, abs, gcd)
    {
        const Int128 big_a(int64_t(1000000000000LL));
        const Int128 big_b(int64_t(987654321000LL));
        const Int128 prod = big_a * big_b;
        check(prod / big_a == big_b && prod % big_a == Int128(0), "Int128 >64-bit mul/div/mod exact");
        const Int128 neg_p = -prod;
        check(abs128(neg_p) == prod && neg_p < prod && (neg_p + prod) == Int128(0), "Int128 signed ops exact");
        check(gcd128(prod, big_a) == big_a, "Int128 gcd exact");
    }
    // Case 1A: 1-sibling
    {
        const std::vector<Rat> p = {Rat(1, 2), Rat(1, 4), Rat(1, 8), Rat(1, 8)};
        const std::vector<Rat> q = {Rat(1, 5), Rat(2, 5), Rat(1, 5), Rat(1, 5)};
        check(exact_wor_marginal_tvd(p, q, 1) == Rat(0), "1A: 1-sibling TVD == 0/1");
    }
    // Case 1B: 2-sibling WoR (including skewed & zero-mass edge)
    {
        const std::vector<Rat> p = {Rat(3, 10), Rat(2, 10), Rat(4, 10), Rat(1, 10)};
        const std::vector<Rat> q = {Rat(1, 2), Rat(1, 4), Rat(1, 8), Rat(1, 8)};
        check(exact_wor_marginal_tvd(p, q, 2) == Rat(0), "1B: 2-sibling WoR TVD == 0/1");
    }
    // Case 1C: 3-sibling WoR (full support & degenerate support where 1-q(d0)==0 or 1-q(d0)-q(d1)==0)
    {
        const std::vector<Rat> p = {Rat(5, 20), Rat(4, 20), Rat(3, 20), Rat(6, 20), Rat(2, 20)};
        const std::vector<Rat> q = {Rat(7, 20), Rat(6, 20), Rat(4, 20), Rat(2, 20), Rat(1, 20)};
        check(exact_wor_marginal_tvd(p, q, 3) == Rat(0), "1C: 3-sibling WoR TVD == 0/1");

        // Degenerate: q has only 1 or 2 non-zero atoms so WoR terminates early with 1 - q(d0) == 0.
        const std::vector<Rat> q_one = {Rat(1), Rat(0), Rat(0), Rat(0), Rat(0)};
        check(exact_wor_marginal_tvd(p, q_one, 3) == Rat(0), "1C-deg1: 1-q(d0)==0 TVD == 0/1");
        const std::vector<Rat> q_two = {Rat(3, 5), Rat(2, 5), Rat(0), Rat(0), Rat(0)};
        check(exact_wor_marginal_tvd(p, q_two, 3) == Rat(0), "1C-deg2: 2-atom q with K=3 TVD == 0/1");
        // Degenerate p == q
        check(exact_wor_marginal_tvd(p, p, 3) == Rat(0), "1C-eq: p==q 3-sibling WoR TVD == 0/1");
    }
    // Case 1D: 2-level recursive tree (root 3 WoR siblings + depth-1 2 WoR siblings for every root child)
    {
        const size_t V = 4;
        const std::vector<Rat> p0 = {Rat(2, 5), Rat(3, 10), Rat(1, 5), Rat(1, 10)};
        const std::vector<Rat> q0 = {Rat(1, 4), Rat(1, 2), Rat(1, 8), Rat(1, 8)};
        const std::array<std::vector<Rat>, 4> p1 = {{
            {Rat(1, 2), Rat(1, 4), Rat(1, 4), Rat(0)},
            {Rat(1, 6), Rat(1, 3), Rat(1, 3), Rat(1, 6)},
            {Rat(0), Rat(1, 2), Rat(1, 4), Rat(1, 4)},
            {Rat(2, 5), Rat(1, 5), Rat(1, 5), Rat(1, 5)},
        }};
        const std::array<std::vector<Rat>, 4> q1 = {{
            {Rat(1, 3), Rat(1, 3), Rat(1, 3), Rat(0)},
            {Rat(1, 2), Rat(1, 4), Rat(1, 8), Rat(1, 8)},
            {Rat(1, 5), Rat(2, 5), Rat(1, 5), Rat(1, 5)},
            {Rat(1, 4), Rat(1, 4), Rat(1, 4), Rat(1, 4)},
        }};

        std::vector<Rat> exact_joint(V * V, Rat(0));
        for (size_t x = 0; x < V; ++x) {
            for (size_t y = 0; y < V; ++y) exact_joint[x * V + y] = p0[x] * p1[x][y];
        }

        // Precompute exact level-1 marginal given x (2-sibling WoR under q1[x]) — and also verify each
        // root trajectory explicitly!
        std::array<std::vector<Rat>, 4> lvl1_marg;
        for (size_t x = 0; x < V; ++x) {
            lvl1_marg[x].assign(V, Rat(0));
            for (size_t c0 = 0; c0 < V; ++c0) {
                if (q1[x][c0] == Rat(0)) continue;
                std::vector<Rat> q1_b;
                if (!make_wor_rat(q1[x], {(int) c0}, q1_b)) {
                    const auto r1 = eval_residual_siblings_exact(p1[x], {(int) c0}, {q1[x]});
                    for (size_t y = 0; y < V; ++y) lvl1_marg[x][y] = lvl1_marg[x][y] + q1[x][c0] * r1.total_dist[y];
                } else {
                    for (size_t c1 = 0; c1 < V; ++c1) {
                        if (q1_b[c1] == Rat(0)) continue;
                        const Rat w1 = q1[x][c0] * q1_b[c1];
                        const auto r1 = eval_residual_siblings_exact(p1[x], {(int) c0, (int) c1}, {q1[x], q1_b});
                        for (size_t y = 0; y < V; ++y) lvl1_marg[x][y] = lvl1_marg[x][y] + w1 * r1.total_dist[y];
                    }
                }
            }
        }

        std::vector<Rat> got_joint(V * V, Rat(0));
        for (size_t d0 = 0; d0 < V; ++d0) {
            if (q0[d0] == Rat(0)) continue;
            std::vector<Rat> q_s1;
            make_wor_rat(q0, {(int) d0}, q_s1);
            for (size_t d1 = 0; d1 < V; ++d1) {
                if (q_s1[d1] == Rat(0)) continue;
                std::vector<Rat> q_s2;
                make_wor_rat(q0, {(int) d0, (int) d1}, q_s2);
                for (size_t d2 = 0; d2 < V; ++d2) {
                    if (q_s2[d2] == Rat(0)) continue;
                    const Rat w0 = q0[d0] * q_s1[d1] * q_s2[d2];
                    const auto r0 = eval_residual_siblings_exact(
                        p0, {(int) d0, (int) d1, (int) d2}, {q0, q_s1, q_s2});
                    // Accepted child m continues into level-1 tree for x = d_m
                    const int ds[3] = {(int) d0, (int) d1, (int) d2};
                    for (int m = 0; m < 3; ++m) {
                        const size_t x = (size_t) ds[m];
                        for (size_t y = 0; y < V; ++y) {
                            got_joint[x * V + y] = got_joint[x * V + y] + w0 * r0.accept_prob[(size_t) m] * lvl1_marg[x][y];
                        }
                    }
                    // Rejected at root: next step draws directly from p1[x]
                    for (size_t x = 0; x < V; ++x) {
                        for (size_t y = 0; y < V; ++y) {
                            got_joint[x * V + y] = got_joint[x * V + y] + w0 * r0.reject_dist[x] * p1[x][y];
                        }
                    }
                }
            }
        }
        check(compute_tvd(got_joint, exact_joint) == Rat(0), "1D: 2-level recursive tree joint TVD == 0/1");
    }
    // Case 1E: Grammar zero-probability masked tokens (p[0]=0 while q[0]>0, and q[3]=0 while p[3]>0)
    {
        const std::vector<Rat> p = {Rat(0), Rat(3, 5), Rat(0), Rat(2, 5), Rat(0)};
        const std::vector<Rat> q = {Rat(1, 2), Rat(1, 4), Rat(1, 4), Rat(0), Rat(0)};
        check(exact_wor_marginal_tvd(p, q, 3) == Rat(0), "1E: grammar zero-prob masked TVD == 0/1");
    }
    // Case 1G: NEGATIVE CONTROL — wrong q for sibling #2 MUST produce TVD > 0/1!
    {
        const std::vector<Rat> p = {Rat(1, 2), Rat(1, 4), Rat(1, 8), Rat(1, 8)};
        const std::vector<Rat> q0 = {Rat(1, 2), Rat(1, 4), Rat(1, 8), Rat(1, 8)};
        // Sub-test (i): sibling #2 drawn WoR from q^{(1)}, but verifier erroneously passed original q0!
        std::vector<Rat> marg_wrong_q0(4, Rat(0));
        for (size_t d0 = 0; d0 < 4; ++d0) {
            std::vector<Rat> q1;
            make_wor_rat(q0, {(int) d0}, q1);
            for (size_t d1 = 0; d1 < 4; ++d1) {
                if (q1[d1] == Rat(0)) continue;
                const Rat w = q0[d0] * q1[d1];
                // BUG: passing q0 instead of q1 for sibling #2
                const auto res = eval_residual_siblings_exact(p, {(int) d0, (int) d1}, {q0, q0});
                for (size_t x = 0; x < 4; ++x) marg_wrong_q0[x] = marg_wrong_q0[x] + w * res.total_dist[x];
            }
        }
        // Wait: for p == q0, sibling 0 is always accepted with prob 1 so sibling 1 is never reached;
        // use p != q0 so sibling #2 is actively tested!
        const std::vector<Rat> p_diff = {Rat(1, 10), Rat(5, 10), Rat(3, 10), Rat(1, 10)};
        std::vector<Rat> marg_bug1(4, Rat(0));
        std::vector<Rat> marg_bug2(4, Rat(0));
        for (size_t d0 = 0; d0 < 4; ++d0) {
            std::vector<Rat> q1;
            make_wor_rat(q0, {(int) d0}, q1);
            for (size_t d1 = 0; d1 < 4; ++d1) {
                if (q1[d1] > Rat(0)) {
                    const Rat w_wor = q0[d0] * q1[d1];
                    const auto res_bug1 = eval_residual_siblings_exact(p_diff, {(int) d0, (int) d1}, {q0, q0});
                    for (size_t x = 0; x < 4; ++x) marg_bug1[x] = marg_bug1[x] + w_wor * res_bug1.total_dist[x];
                }
                // Sub-test (ii): sibling #2 drawn WITH replacement from q0, verifier erroneously passed WoR q1!
                const Rat w_wr = q0[d0] * q0[d1];
                const auto res_bug2 = eval_residual_siblings_exact(p_diff, {(int) d0, (int) d1}, {q0, q1});
                for (size_t x = 0; x < 4; ++x) marg_bug2[x] = marg_bug2[x] + w_wr * res_bug2.total_dist[x];
            }
        }
        const Rat tvd_bug1 = compute_tvd(marg_bug1, p_diff);
        const Rat tvd_bug2 = compute_tvd(marg_bug2, p_diff);
        check(tvd_bug1 > Rat(0), "1G-neg1: wrong unnormalized q0 for WoR sib2 detected (TVD > 0)");
        check(tvd_bug2 > Rat(0), "1G-neg2: wrong WoR q1 for WR sib2 detected (TVD > 0)");
        std::printf("[PASS] Exact portable 128-bit TVD==0/1 proofs + negative controls (bug1=%.6f, bug2=%.6f)\n",
                    tvd_bug1.to_double(), tvd_bug2.to_double());
    }
}

// ---------------------------------------------------------------------------
// 1H. End-to-End slot_budget=4 Filtration-Exactness Proof + 200K MC Regression
// ---------------------------------------------------------------------------
void test_slot_budget_filtration_exactness() {
    // Exact counterexample for slot_budget=4 filtration measurability under calibrated Solo a_step:
    //   Depth 0: q_0 = {10: 0.5, 20: 0.4, 30: 0.1},        p_0 = {10: 0.4, 20: 0.3, 30: 0.3}
    //   Depth 1: q_1 = {100: 0.4, 101: 0.3, 102: 0.3},     p_1 = {100: 0.5, 101: 0.25, 102: 0.25}
    //   Depth 2: q_2 = {200: 0.25, 201: 0.25, 202: 0.25, 203: 0.25}, p_2 = {200: 0.5, 201: 0.5}
    //   nd = 3, max_depth = 3, slot_budget = 4, sel_view = nullptr.
    // With calibrated a_step (a0=0.6996, a1=0.6028, a2=0.565 -> Spine[3]=0.2383):
    //   d0 in {10, 20}: R2_0 gain (0.2403 / 0.2503) > Spine[3] (0.2383) -> omits Spine[3], adds R2_0
    //   d0 == 30:       R2_0 gain (0.1669)          < Spine[3] (0.2383) -> includes Spine[3]
    // Spine 3 inclusion must depend ONLY on F_0 (never on realized main_toks[2]).
    constexpr int32_t kTok0[3] = {10, 20, 30};
    const std::vector<Rat> q0_rat = {Rat(5, 10), Rat(4, 10), Rat(1, 10)};
    const std::vector<Rat> p0_rat = {Rat(4, 10), Rat(3, 10), Rat(3, 10)};

    constexpr int32_t kTok1[3] = {100, 101, 102};
    const std::vector<Rat> q1_rat = {Rat(4, 10), Rat(3, 10), Rat(3, 10)};
    const std::vector<Rat> p1_rat = {Rat(1, 2), Rat(1, 4), Rat(1, 4)};

    constexpr int32_t kTok2[4] = {200, 201, 202, 203};
    const std::vector<Rat> q2_rat = {Rat(1, 4), Rat(1, 4), Rat(1, 4), Rat(1, 4)};
    const std::vector<Rat> p2_rat = {Rat(1, 2), Rat(1, 2), Rat(0), Rat(0)};

    constexpr int K = 4;
    const int32_t q_ids_buf[3 * K] = {
        10, 20, 30, -1,
        100, 101, 102, -1,
        200, 201, 202, 203,
    };
    const float q_p_buf[3 * K] = {
        0.5f, 0.4f, 0.1f, 0.0f,
        0.4f, 0.3f, 0.3f, 0.0f,
        0.25f, 0.25f, 0.25f, 0.25f,
    };

    auto tok0_to_idx = [](int32_t t) noexcept -> int {
        if (t == 10) return 0;
        if (t == 20) return 1;
        if (t == 30) return 2;
        return -1;
    };
    auto tok1_to_idx = [](int32_t t) noexcept -> int {
        if (t == 100) return 0;
        if (t == 101) return 1;
        if (t == 102) return 2;
        return -1;
    };
    auto tok2_to_idx = [](int32_t t) noexcept -> int {
        if (t >= 200 && t <= 203) return t - 200;
        return -1;
    };

    // Part A: Exact rational enumeration over (d0, r2_0, d1, d2) -> TVD == 0/1
    std::vector<Rat> exact_x0(3, Rat(0));
    std::vector<Rat> exact_x1(3, Rat(0));
    std::vector<Rat> exact_x2(4, Rat(0));
    bool saw_with_spine3 = false;
    bool saw_without_spine3 = false;

    for (int d0_i = 0; d0_i < 3; ++d0_i) {
        std::vector<Rat> q0_wor;
        check(make_wor_rat(q0_rat, {d0_i}, q0_wor), "filtration exact q0_wor");
        for (int d1_i = 0; d1_i < 3; ++d1_i) {
            bool first_d2_has_spine3 = false;
            for (int d2_i = 0; d2_i < 4; ++d2_i) {
                int32_t main_toks[3] = {kTok0[d0_i], kTok1[d1_i], kTok2[d2_i]};
                // Probe one build to see whether R2_0 is allocated (depends only on F_0).
                std::mt19937_64 probe_rng(42);
                ResidualTree16LaneInput probe_lane{};
                probe_lane.anchor = 1;
                probe_lane.main_toks = main_toks;
                probe_lane.main_q_ids = q_ids_buf;
                probe_lane.main_q_p = q_p_buf;
                probe_lane.nd = 3;
                probe_lane.q_stride_k = K;
                probe_lane.max_nodes_cap = 16;
                probe_lane.max_depth_cap = 3;
                probe_lane.elig_idx = 0;
                probe_lane.draw_temp = 0.6f;
                probe_lane.rng = &probe_rng;
                std::vector<ResidualTree16Slot> probe_out;
                build_batch_residual_trees16(&probe_lane, 1, nullptr, 4, probe_out, 4);
                int root_ch_cnt = 0;
                for (int u = 1; u < probe_out[0].tree.n; ++u) {
                    if (probe_out[0].tree.parent[u] == 0) ++root_ch_cnt;
                }
                const bool has_r2 = (root_ch_cnt >= 2);
                const bool has_spine3 = (probe_out[0].tree.depth[probe_out[0].tree.n - 1] == 3 ||
                                         (probe_out[0].tree.n == 4 && probe_out[0].tree.is_linear == 1));
                if (d2_i == 0) {
                    first_d2_has_spine3 = has_spine3;
                } else {
                    check(has_spine3 == first_d2_has_spine3,
                          "filtration invariant: Spine 3 inclusion must not depend on realized main_toks[2]");
                }
                if (has_spine3) saw_with_spine3 = true;
                else saw_without_spine3 = true;

                auto eval_slot = [&](const ResidualTree16Slot& sl, Rat w) {
                    std::vector<int> root_ch;
                    for (int u = 1; u < sl.tree.n; ++u) {
                        if (sl.tree.parent[u] == 0) root_ch.push_back(u);
                    }
                    std::vector<int> sib0_toks;
                    std::vector<std::vector<Rat>> sib0_q;
                    std::vector<int> excl0;
                    for (int u : root_ch) {
                        const int ti = tok0_to_idx(sl.toks[u]);
                        check(ti >= 0, "valid root child token");
                        sib0_toks.push_back(ti);
                        std::vector<Rat> qm;
                        check(make_wor_rat(q0_rat, excl0, qm), "exact WOR dist for root child");
                        sib0_q.push_back(qm);
                        excl0.push_back(ti);
                    }
                    const auto res0 = eval_residual_siblings_exact(p0_rat, sib0_toks, sib0_q);
                    for (int x = 0; x < 3; ++x)
                        exact_x0[(size_t) x] = exact_x0[(size_t) x] + w * res0.total_dist[(size_t) x];

                    std::vector<Rat> x1_cond(3, Rat(0));
                    std::vector<Rat> x2_cond(4, Rat(0));
                    Rat acc0_sum(0);
                    for (size_t m = 0; m < root_ch.size(); ++m) {
                        const Rat am = res0.accept_prob[m];
                        acc0_sum = acc0_sum + am;
                        if (am == Rat(0)) continue;
                        const int u = root_ch[m];
                        std::vector<int> uch;
                        for (int v = u + 1; v < sl.tree.n; ++v) {
                            if (sl.tree.parent[v] == u) uch.push_back(v);
                        }
                        if (uch.empty()) {
                            for (int y = 0; y < 3; ++y)
                                x1_cond[(size_t) y] = x1_cond[(size_t) y] + am * p1_rat[(size_t) y];
                            for (int z = 0; z < 4; ++z)
                                x2_cond[(size_t) z] = x2_cond[(size_t) z] + am * p2_rat[(size_t) z];
                        } else {
                            std::vector<int> s1_toks;
                            std::vector<std::vector<Rat>> s1_q;
                            std::vector<int> excl1;
                            for (int v : uch) {
                                const int yi = tok1_to_idx(sl.toks[v]);
                                check(yi >= 0, "valid depth-1 token");
                                s1_toks.push_back(yi);
                                std::vector<Rat> qm;
                                check(make_wor_rat(q1_rat, excl1, qm), "exact WOR dist for depth-1 child");
                                s1_q.push_back(qm);
                                excl1.push_back(yi);
                            }
                            const auto res1 = eval_residual_siblings_exact(p1_rat, s1_toks, s1_q);
                            for (int y = 0; y < 3; ++y)
                                x1_cond[(size_t) y] = x1_cond[(size_t) y] + am * res1.total_dist[(size_t) y];

                            Rat acc1_sum(0);
                            for (size_t m1 = 0; m1 < uch.size(); ++m1) {
                                const Rat am1 = res1.accept_prob[m1];
                                acc1_sum = acc1_sum + am1;
                                if (am1 == Rat(0)) continue;
                                const int v = uch[m1];
                                std::vector<int> vch;
                                for (int c = v + 1; c < sl.tree.n; ++c) {
                                    if (sl.tree.parent[c] == v) vch.push_back(c);
                                }
                                if (vch.empty()) {
                                    for (int z = 0; z < 4; ++z)
                                        x2_cond[(size_t) z] = x2_cond[(size_t) z] + (am * am1) * p2_rat[(size_t) z];
                                } else {
                                    std::vector<int> s2_toks;
                                    std::vector<std::vector<Rat>> s2_q;
                                    std::vector<int> excl2;
                                    for (int c : vch) {
                                        const int zi = tok2_to_idx(sl.toks[c]);
                                        check(zi >= 0, "valid depth-2 token");
                                        s2_toks.push_back(zi);
                                        std::vector<Rat> qm;
                                        check(make_wor_rat(q2_rat, excl2, qm), "exact WOR dist for depth-2 child");
                                        s2_q.push_back(qm);
                                        excl2.push_back(zi);
                                    }
                                    const auto res2 = eval_residual_siblings_exact(p2_rat, s2_toks, s2_q);
                                    for (int z = 0; z < 4; ++z)
                                        x2_cond[(size_t) z] = x2_cond[(size_t) z] + (am * am1) * res2.total_dist[(size_t) z];
                                }
                            }
                            const Rat rej1 = Rat(1) - acc1_sum;
                            if (rej1 > Rat(0)) {
                                for (int z = 0; z < 4; ++z)
                                    x2_cond[(size_t) z] = x2_cond[(size_t) z] + (am * rej1) * p2_rat[(size_t) z];
                            }
                        }
                    }
                    const Rat rej0 = Rat(1) - acc0_sum;
                    if (rej0 > Rat(0)) {
                        for (int y = 0; y < 3; ++y)
                            x1_cond[(size_t) y] = x1_cond[(size_t) y] + rej0 * p1_rat[(size_t) y];
                        for (int z = 0; z < 4; ++z)
                            x2_cond[(size_t) z] = x2_cond[(size_t) z] + rej0 * p2_rat[(size_t) z];
                    }
                    for (int y = 0; y < 3; ++y) exact_x1[(size_t) y] = exact_x1[(size_t) y] + w * x1_cond[(size_t) y];
                    for (int z = 0; z < 4; ++z) exact_x2[(size_t) z] = exact_x2[(size_t) z] + w * x2_cond[(size_t) z];
                };

                const Rat base_w = q0_rat[(size_t) d0_i] * q1_rat[(size_t) d1_i] * q2_rat[(size_t) d2_i];
                if (!has_r2) {
                    eval_slot(probe_out[0], base_w);
                } else {
                    int seen_r2_mask = 0;
                    ResidualTree16Slot slot_by_r2[3]{};
                    for (uint64_t seed = 1; seed < 10000 && seen_r2_mask != (7 ^ (1 << d0_i)); ++seed) {
                        std::mt19937_64 rng(seed);
                        probe_lane.rng = &rng;
                        std::vector<ResidualTree16Slot> out;
                        build_batch_residual_trees16(&probe_lane, 1, nullptr, 4, out, 4);
                        int r2_node = -1;
                        int ch_seen = 0;
                        for (int u = 1; u < out[0].tree.n; ++u) {
                            if (out[0].tree.parent[u] == 0) {
                                if (ch_seen == 1) {
                                    r2_node = u;
                                    break;
                                }
                                ++ch_seen;
                            }
                        }
                        check(r2_node > 0, "filtration R2_0 allocated");
                        const int r2_i = tok0_to_idx(out[0].toks[r2_node]);
                        check(r2_i >= 0 && r2_i != d0_i, "filtration R2_0 excludes d0");
                        if (!(seen_r2_mask & (1 << r2_i))) {
                            seen_r2_mask |= (1 << r2_i);
                            slot_by_r2[r2_i] = out[0];
                        }
                    }
                    check(seen_r2_mask == (7 ^ (1 << d0_i)), "enumerated all WOR R2_0 realizations");
                    for (int r2_i = 0; r2_i < 3; ++r2_i) {
                        if (r2_i == d0_i) continue;
                        eval_slot(slot_by_r2[r2_i], base_w * q0_wor[(size_t) r2_i]);
                    }
                }
            }
        }
    }
    check(saw_with_spine3 && saw_without_spine3,
          "filtration counterexample exercises both Spine 3 included and omitted regimes");
    check(compute_tvd(exact_x0, p0_rat) == Rat(0), "filtration exact X0 TVD == 0/1");
    check(compute_tvd(exact_x1, p1_rat) == Rat(0), "filtration exact X1 TVD == 0/1");
    check(compute_tvd(exact_x2, p2_rat) == Rat(0), "filtration exact X2 TVD == 0/1");

    // Part B: 200,000 end-to-end live MC trials (build_batch_residual_trees16 + verify_residual_siblings_dist)
    constexpr int kTrials = 200000;
    std::mt19937_64 draft_rng(0xF117A710ULL);
    std::mt19937_64 plan_rng(0xF117A711ULL);
    std::mt19937_64 ver_rng(0xF117A712ULL);

    const int32_t p0_ids[3] = {10, 20, 30};
    const double p0_probs[3] = {0.4, 0.3, 0.3};
    const int32_t p1_ids[3] = {100, 101, 102};
    const double p1_probs[3] = {0.5, 0.25, 0.25};
    const int32_t p2_ids[4] = {200, 201, 202, 203};
    const double p2_probs[4] = {0.5, 0.5, 0.0, 0.0};

    int cnt_x0_10 = 0;
    int cnt_x1_100 = 0;
    int cnt_x2_200 = 0;
    std::vector<ResidualTree16Slot> slots;
    for (int t = 0; t < kTrials; ++t) {
        const double u0 = std::generate_canonical<double, 53>(draft_rng);
        const int32_t d0 = (u0 < 0.5) ? 10 : ((u0 < 0.9) ? 20 : 30);
        const double u1 = std::generate_canonical<double, 53>(draft_rng);
        const int32_t d1 = (u1 < 0.4) ? 100 : ((u1 < 0.7) ? 101 : 102);
        const double u2 = std::generate_canonical<double, 53>(draft_rng);
        const int32_t d2 = 200 + std::min(3, int(u2 * 4.0));
        int32_t main_toks[3] = {d0, d1, d2};

        ResidualTree16LaneInput lane{};
        lane.anchor = 1;
        lane.main_toks = main_toks;
        lane.main_q_ids = q_ids_buf;
        lane.main_q_p = q_p_buf;
        lane.nd = 3;
        lane.q_stride_k = K;
        lane.max_nodes_cap = 16;
        lane.max_depth_cap = 3;
        lane.elig_idx = 0;
        lane.draw_temp = 0.6f;
        lane.rng = &plan_rng;
        build_batch_residual_trees16(&lane, 1, nullptr, 4, slots, 4);
        const auto& sl = slots[0];

        auto gather_ch = [&](int parent, int nodes_out[16], int32_t toks_out[16], TreeNodeProposal props_out[16]) {
            int k = 0;
            for (int u = parent + 1; u < sl.tree.n; ++u) {
                if (sl.tree.parent[u] == parent) {
                    nodes_out[k] = u;
                    toks_out[k] = sl.toks[u];
                    props_out[k] = sl.prop[u];
                    ++k;
                }
            }
            return k;
        };
        int s0_nodes[16]{};
        int32_t s0_toks[16]{};
        TreeNodeProposal s0_props[16]{};
        const int k0 = gather_ch(0, s0_nodes, s0_toks, s0_props);
        const auto r0 = verify_residual_siblings_dist(p0_ids, p0_probs, 3, 256, s0_toks, s0_props, k0, ver_rng);
        if (r0.token == 10) ++cnt_x0_10;

        int32_t x1 = -1;
        int32_t x2 = -1;
        if (r0.accepted) {
            const int u1_node = s0_nodes[r0.accepted_child_idx];
            int s1_nodes[16]{};
            int32_t s1_toks[16]{};
            TreeNodeProposal s1_props[16]{};
            const int k1 = gather_ch(u1_node, s1_nodes, s1_toks, s1_props);
            if (k1 > 0) {
                const auto r1 = verify_residual_siblings_dist(p1_ids, p1_probs, 3, 256, s1_toks, s1_props, k1, ver_rng);
                x1 = r1.token;
                if (r1.accepted) {
                    const int u2_node = s1_nodes[r1.accepted_child_idx];
                    int s2_nodes[16]{};
                    int32_t s2_toks[16]{};
                    TreeNodeProposal s2_props[16]{};
                    const int k2 = gather_ch(u2_node, s2_nodes, s2_toks, s2_props);
                    if (k2 > 0) {
                        const auto r2 =
                            verify_residual_siblings_dist(p2_ids, p2_probs, 4, 256, s2_toks, s2_props, k2, ver_rng);
                        x2 = r2.token;
                    }
                }
            }
        }
        if (x1 < 0) {
            const double ux = std::generate_canonical<double, 53>(ver_rng);
            x1 = (ux < 0.5) ? 100 : ((ux < 0.75) ? 101 : 102);
        }
        if (x2 < 0) {
            x2 = (std::generate_canonical<double, 53>(ver_rng) < 0.5) ? 200 : 201;
        }
        if (x1 == 100) ++cnt_x1_100;
        if (x2 == 200) ++cnt_x2_200;
    }
    const double p0_emp = double(cnt_x0_10) / double(kTrials);
    const double p1_emp = double(cnt_x1_100) / double(kTrials);
    const double p2_emp = double(cnt_x2_200) / double(kTrials);
    const double exp_half = 0.5 * double(kTrials);
    const double d2_diff = double(cnt_x2_200) - exp_half;
    const double chi2_2 = 2.0 * (d2_diff * d2_diff) / exp_half;

    check(std::fabs(p0_emp - 0.4) < 0.005, "filtration MC: |P_emp(X0==10) - 0.40| < 0.005");
    check(std::fabs(p1_emp - 0.5) < 0.005, "filtration MC: |P_emp(X1==100) - 0.50| < 0.005");
    check(std::fabs(p2_emp - 0.5) < 0.005, "filtration MC: |P_emp(X2==200) - 0.50| < 0.005");
    check(chi2_2 < 10.83, "filtration MC X2: chi2 < 10.83 (p > 0.001)");
    std::printf("[PASS] Slot-budget=4 filtration exactness: rational TVD=0/1, MC 200K P(X0=10)=%.5f P(X1=100)=%.5f P(X2=200)=%.5f (chi2=%.3f)\n",
                p0_emp, p1_emp, p2_emp, chi2_2);
}

// ---------------------------------------------------------------------------
// 2. Degenerate boundary checks directly on live verify_residual_siblings_dist
// ---------------------------------------------------------------------------
void test_live_verifier_boundaries() {
    std::mt19937_64 rng(0xB00B135ULL);
    const int32_t ids[4] = {10, 20, 30, 40};

    // p == q -> 100% accept sibling 0 across 1000 draws
    {
        const double tp[4] = {0.25, 0.25, 0.25, 0.25};
        TreeNodeProposal prop{};
        prop.q_n = 4;
        for (int i = 0; i < 4; ++i) {
            prop.q_ids[i] = ids[i];
            prop.q_p[i] = 0.25f;
        }
        const int32_t st[1] = {20};
        for (int t = 0; t < 1000; ++t) {
            const auto res = verify_residual_siblings_dist(ids, tp, 4, 64, st, &prop, 1, rng);
            check(res.accepted && res.accepted_child_idx == 0 && res.token == 20, "p==q always accepts sib0");
        }
    }

    // p_d == 0 -> never accepted, emits valid support token
    {
        const double tp[4] = {0.0, 0.6, 0.4, 0.0};
        TreeNodeProposal prop{};
        prop.q_n = 2;
        prop.q_ids[0] = 10; prop.q_p[0] = 0.7f;
        prop.q_ids[1] = 40; prop.q_p[1] = 0.3f;
        const int32_t st[1] = {10};
        for (int t = 0; t < 500; ++t) {
            const auto res = verify_residual_siblings_dist(ids, tp, 4, 64, st, &prop, 1, rng);
            check(!res.accepted && (res.token == 20 || res.token == 30), "p_d==0 never accepts masked token");
        }
    }

    // q_d == 0 -> never accepted, residual unchanged
    {
        const double tp[4] = {0.5, 0.5, 0.0, 0.0};
        TreeNodeProposal prop{};
        prop.q_n = 2;
        prop.q_ids[0] = 20; prop.q_p[0] = 0.5f;
        prop.q_ids[1] = 30; prop.q_p[1] = 0.5f;
        const int32_t st[1] = {10};  // not in prop -> q_d == 0
        for (int t = 0; t < 200; ++t) {
            const auto res = verify_residual_siblings_dist(ids, tp, 4, 64, st, &prop, 1, rng);
            check(!res.accepted && (res.token == 10 || res.token == 20), "q_d==0 never accepts");
        }
    }

    // 1 - q(d1) == 0 -> sample_wor_distribution must return false without fabricating sibling
    {
        const int32_t b_ids[2] = {7, 8};
        const float b_p[2] = {1.0f, 0.0f};
        const int32_t excl[1] = {7};
        int32_t tok_out = -1;
        TreeNodeProposal out_p{};
        const auto rng_before = rng;
        const bool ok = sample_wor_distribution(b_ids, b_p, 2, excl, 1, rng, tok_out, out_p);
        check(!ok, "sample_wor_distribution returns false when remaining mass == 0");
        check(rng == rng_before, "sample_wor_distribution does not consume RNG when remaining mass == 0");
    }

    // Duplicate IDs & NaN/negative entries in sib_props safely merged/ignored
    {
        const double tp[3] = {0.5, 0.3, 0.2};
        const int32_t c_ids[3] = {5, 6, 7};
        TreeNodeProposal messy{};
        messy.q_n = 5;
        messy.q_ids[0] = 5; messy.q_p[0] = 0.25f;
        messy.q_ids[1] = 5; messy.q_p[1] = 0.25f;  // duplicate id 5 -> total 0.5
        messy.q_ids[2] = -1; messy.q_p[2] = 0.9f;  // invalid id ignored
        messy.q_ids[3] = 6; messy.q_p[3] = std::numeric_limits<float>::quiet_NaN();
        messy.q_ids[4] = 7; messy.q_p[4] = 0.5f;
        const int32_t st[1] = {5};
        for (int t = 0; t < 200; ++t) {
            const auto res = verify_residual_siblings_dist(c_ids, tp, 3, 64, st, &messy, 1, rng);
            check(res.accepted && res.token == 5, "messy prop with dup IDs merges to q(5)=0.5 == p(5)");
        }
    }
    std::printf("[PASS] Live verifier boundary checks\n");
}

// ---------------------------------------------------------------------------
// 3. T=0.6 Monte Carlo Chi-Squared Test (200,000 trials) + Sampler integration
// ---------------------------------------------------------------------------
// Regularized upper incomplete gamma Q(a, x) for exact chi-squared p-value.
double gamma_q(double a, double x) noexcept {
    if (x <= 0.0) return 1.0;
    const double gln = std::lgamma(a);
    if (x < a + 1.0) {
        // Series representation for P(a, x), return 1 - P
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
        }
        const double p = sum * std::exp(-x + a * std::log(x) - gln);
        return std::clamp(1.0 - p, 0.0, 1.0);
    }
    // Lentz continued fraction for Q(a, x)
    constexpr double kFpMin = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / kFpMin;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 400; ++i) {
        const double an = -double(i) * (double(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kFpMin) d = kFpMin;
        c = b + an / c;
        if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-14) break;
    }
    return std::clamp(std::exp(-x + a * std::log(x) - gln) * h, 0.0, 1.0);
}

std::vector<double> softmax_temp(const std::vector<float>& logits, float temp) {
    const size_t V = logits.size();
    double mx = -1e300;
    for (float v : logits) mx = std::max(mx, double(v));
    std::vector<double> p(V, 0.0);
    double z = 0.0;
    for (size_t i = 0; i < V; ++i) {
        p[i] = std::exp((double(logits[i]) - mx) / double(temp));
        z += p[i];
    }
    for (double& v : p) v /= z;
    return p;
}

void test_monte_carlo_chi2_t06() {
    constexpr int kTrials = 200000;
    constexpr int V = 8;
    constexpr float kTemp = 0.6f;

    const std::vector<float> tgt_logits0 = {1.8f, 1.45f, 1.15f, 0.9f, 0.55f, 0.3f, 0.0f, -0.4f};
    const std::vector<float> dft_logits0 = {1.5f, 1.65f, 1.2f, 0.6f, 0.7f, 0.1f, -0.1f, -0.5f};
    const auto p0 = softmax_temp(tgt_logits0, kTemp);
    const auto q0_d = softmax_temp(dft_logits0, kTemp);

    std::array<std::vector<double>, V> p1;
    std::array<std::vector<double>, V> q1_d;
    for (int x = 0; x < V; ++x) {
        std::vector<float> tl(V), dl(V);
        for (int y = 0; y < V; ++y) {
            tl[y] = 1.3f * std::cos(0.7f * float((x + 1) * (y + 2))) + 0.35f * float((x + y) % 3);
            dl[y] = tl[y] + 0.35f * std::sin(1.1f * float(x * 3 + y));
        }
        p1[x] = softmax_temp(tl, kTemp);
        q1_d[x] = softmax_temp(dl, kTemp);
    }

    int32_t ids[V];
    float q0_f[V];
    for (int i = 0; i < V; ++i) {
        ids[i] = i;
        q0_f[i] = static_cast<float>(q0_d[i]);
    }

    std::mt19937_64 rng_draft(0x123456789ABCDEF0ULL);
    std::mt19937_64 rng_verify(0xFEDCBA9876543210ULL);
    std::mt19937_64 rng_1sib(0x1122334455667788ULL);

    std::array<int64_t, V> cnt0{};
    std::array<int64_t, V * V> cnt_joint{};
    int64_t acc3 = 0;
    int64_t acc1 = 0;

    for (int tr = 0; tr < kTrials; ++tr) {
        // Draw 3 root siblings without replacement using live sample_wor_distribution
        int32_t sib_t[3]{};
        TreeNodeProposal sib_p[3]{};
        int n_sib = 0;
        for (int m = 0; m < 3; ++m) {
            if (sample_wor_distribution(ids, q0_f, V, sib_t, n_sib, rng_draft, sib_t[n_sib], sib_p[n_sib])) {
                ++n_sib;
            }
        }
        check(n_sib == 3, "MC: 3 WoR root siblings drawn");

        // Compare 1-sibling acceptance rate on same sib0
        {
            const auto r1 = verify_residual_siblings_dist(ids, p0.data(), V, V, sib_t, sib_p, 1, rng_1sib);
            if (r1.accepted) ++acc1;
        }

        const auto r0 = verify_residual_siblings_dist(ids, p0.data(), V, V, sib_t, sib_p, n_sib, rng_verify);
        const int x0 = r0.token;
        ++cnt0[(size_t) x0];
        if (r0.accepted) ++acc3;

        int x1 = 0;
        if (r0.accepted) {
            // Level-1: 2 WoR siblings conditioned on accepted x0
            float q1_f[V];
            for (int y = 0; y < V; ++y) q1_f[y] = static_cast<float>(q1_d[(size_t) x0][(size_t) y]);
            int32_t c_t[2]{};
            TreeNodeProposal c_p[2]{};
            int n_c = 0;
            for (int m = 0; m < 2; ++m) {
                if (sample_wor_distribution(ids, q1_f, V, c_t, n_c, rng_draft, c_t[n_c], c_p[n_c])) {
                    ++n_c;
                }
            }
            const auto r1 = verify_residual_siblings_dist(ids, p1[(size_t) x0].data(), V, V, c_t, c_p, n_c, rng_verify);
            x1 = r1.token;
        } else {
            // Rejected at root -> draw x1 directly from target p1[x0]
            const double u = std::generate_canonical<double, 53>(rng_verify);
            double cum = 0.0;
            x1 = V - 1;
            for (int y = 0; y < V; ++y) {
                cum += p1[(size_t) x0][(size_t) y];
                if (u < cum) {
                    x1 = y;
                    break;
                }
            }
        }
        ++cnt_joint[(size_t) (x0 * V + x1)];
    }

    // Marginal level-0 chi2 & max abs error
    double chi2_0 = 0.0;
    double max_err_0 = 0.0;
    for (int x = 0; x < V; ++x) {
        const double exp_c = p0[(size_t) x] * double(kTrials);
        const double diff = double(cnt0[(size_t) x]) - exp_c;
        chi2_0 += (diff * diff) / exp_c;
        max_err_0 = std::max(max_err_0, std::fabs(double(cnt0[(size_t) x]) / double(kTrials) - p0[(size_t) x]));
    }
    const double pval_0 = gamma_q(0.5 * double(V - 1), 0.5 * chi2_0);

    // Joint (x0, x1) chi2 & max abs error
    double chi2_j = 0.0;
    double max_err_j = 0.0;
    for (int x = 0; x < V; ++x) {
        for (int y = 0; y < V; ++y) {
            const double p_xy = p0[(size_t) x] * p1[(size_t) x][(size_t) y];
            const double exp_c = p_xy * double(kTrials);
            const double obs_c = double(cnt_joint[(size_t) (x * V + y)]);
            const double diff = obs_c - exp_c;
            chi2_j += (diff * diff) / exp_c;
            max_err_j = std::max(max_err_j, std::fabs(obs_c / double(kTrials) - p_xy));
        }
    }
    const double pval_j = gamma_q(0.5 * double(V * V - 1), 0.5 * chi2_j);

    const double rate3 = double(acc3) / double(kTrials);
    const double rate1 = double(acc1) / double(kTrials);
    std::printf("[INFO] MC 200K T=0.6: L0 chi2=%.3f (p=%.4f, max|dp|=%.5f), Joint64 chi2=%.3f (p=%.4f, max|dp|=%.5f), acc3=%.4f vs acc1=%.4f\n",
                chi2_0, pval_0, max_err_0, chi2_j, pval_j, max_err_j, rate3, rate1);
    check(pval_0 > 0.01, "MC L0 chi2 p > 0.01");
    check(max_err_0 < 0.004, "MC L0 max|p_hat - p| < 0.004");
    check(pval_j > 0.01, "MC Joint64 chi2 p > 0.01");
    check(max_err_j < 0.004, "MC Joint64 max|p_hat - p| < 0.004");
    check(rate3 > rate1 + 0.05, "3-sibling WoR acceptance strictly beats 1-sibling");

    // Sampler::verify_leviathan_siblings & try_verify_leviathan_siblings_from_topk + grammar bitmask
    {
        Sampler sampler;
        Sampling s{};
        s.temperature = kTemp;
        s.top_k = 20;
        s.top_p = 0.95f;
        const std::vector<int32_t> hist;
        std::vector<float> logits(64, -20.0f);
        for (int i = 0; i < V; ++i) logits[(size_t) i] = tgt_logits0[(size_t) i];

        // Build matching TopKRow with all 64 entries sorted desc
        TopKRow tk{};
        std::vector<int> ord(64);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return logits[(size_t) a] != logits[(size_t) b] ? (logits[(size_t) a] > logits[(size_t) b]) : (a < b);
        });
        for (int i = 0; i < TopKRow::kCap; ++i) {
            tk.ids[i] = ord[(size_t) i];
            tk.vals[i] = logits[(size_t) ord[(size_t) i]];
        }
        tk.count = TopKRow::kCap;
        tk.flags = 0u;

        // Grammar mask banning token 0 and token 2
        int32_t gmask[2] = {~int32_t((1u << 0) | (1u << 2)), -1};

        int32_t sib_t[2] = {0, 1};
        TreeNodeProposal sib_p[2]{};
        sib_p[0].q_n = 4;
        for (int i = 0; i < 4; ++i) {
            sib_p[0].q_ids[i] = i;
            sib_p[0].q_p[i] = 0.25f;
        }
        sib_p[1].q_n = 3;
        sib_p[1].q_ids[0] = 1; sib_p[1].q_p[0] = 1.0f / 3.0f;
        sib_p[1].q_ids[1] = 2; sib_p[1].q_p[1] = 1.0f / 3.0f;
        sib_p[1].q_ids[2] = 3; sib_p[1].q_p[2] = 1.0f / 3.0f;

        // (a) Grammar active: topk declines without mutating RNG, full path enforces grammar mask
        std::mt19937_64 r_gram(777);
        int acc_gram_sib1 = 0;
        for (int t = 0; t < 2000; ++t) {
            const auto rng_snap = r_gram;
            ResidualVerifyResult rk{};
            const bool declined = !sampler.try_verify_leviathan_siblings_from_topk(
                tk, 64, s, hist, r_gram, sib_t, sib_p, 2, rk, gmask);
            check(declined && r_gram == rng_snap, "Sampler topk declines grammar cleanly without touching RNG");
            const ResidualVerifyResult rf = sampler.verify_leviathan_siblings(
                logits.data(), 64, s, hist, r_gram, sib_t, sib_p, 2, gmask);
            const int af = rf.accepted ? rf.accepted_child_idx : -1;
            check(rf.token != 0 && rf.token != 2, "Sampler full respects grammar mask");
            check(af != 0, "Banned sibling 0 is never accepted");
            if (af == 1) ++acc_gram_sib1;
        }
        check(acc_gram_sib1 > 100, "Sampler grammar path accepts sibling 1 via residual step");

        // (b) No grammar, top_k=20, top_p=0.95: use over-confident q(0)=0.85 > p(0) so sib0 rejects ~50%
        //     and sib1 is actively verified through the residual step; topk must match full bit-for-bit.
        sib_p[0].q_p[0] = 0.85f;
        sib_p[0].q_p[1] = 0.05f;
        sib_p[0].q_p[2] = 0.05f;
        sib_p[0].q_p[3] = 0.05f;
        std::mt19937_64 r_full(888), r_topk(888);
        int acc_full_cnt = 0, acc_topk_cnt = 0;
        for (int t = 0; t < 2000; ++t) {
            const ResidualVerifyResult rf = sampler.verify_leviathan_siblings(
                logits.data(), 64, s, hist, r_full, sib_t, sib_p, 2, nullptr);
            ResidualVerifyResult rk{};
            const bool fast = sampler.try_verify_leviathan_siblings_from_topk(
                tk, 64, s, hist, r_topk, sib_t, sib_p, 2, rk, nullptr);
            const int af = rf.accepted ? rf.accepted_child_idx : -1;
            const int ak = rk.accepted ? rk.accepted_child_idx : -1;
            check(fast, "Sampler topk fast path succeeds for top_k=20, top_p=0.95");
            check(rf.token == rk.token && af == ak, "Sampler full and topk produce identical results on identical RNG");
            if (af == 1) ++acc_full_cnt;
            if (ak == 1) ++acc_topk_cnt;
        }
        check(acc_full_cnt > 100 && acc_full_cnt == acc_topk_cnt, "Sampler topk+full sibling 1 residual match");
        std::printf("[PASS] Sampler verify_leviathan_siblings (full == topk, grammar-safe, acc_sib1=%d/2000, gram_sib1=%d/2000)\n",
                    acc_full_cnt, acc_gram_sib1);
    }
}

// ---------------------------------------------------------------------------
// 4. Bilinear BF16 & Q4_0 Exact Scoring Parity Test
// ---------------------------------------------------------------------------
uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32_ref(uint16_t h) noexcept {
    uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_fp16_ref(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp > 15) return uint16_t(sign | 0x7BFFu);
    if (exp < -14) return uint16_t(sign);
    return uint16_t(sign | (uint32_t(exp + 15) << 10) | (mant >> 13));
}

float fp16_to_f32_ref(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float f = std::ldexp(float(m), -24);
            if (s) f = -f;
            return f;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Pack 32-element Q4_0 block using exact ggml split-half layout matching dflash2.metal::df2_q4row_at
void pack_q4_0_row(const float* src, int rank, uint8_t* dst, std::vector<float>& deq_out) {
    deq_out.resize((size_t) rank);
    const int nb = rank >> 5;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
        const uint16_t dh = f32_to_fp16_ref(amax > 0.0f ? (amax / 7.0f) : 0.0f);
        const float d = fp16_to_f32_ref(dh);
        uint8_t* blk = dst + size_t(b) * 18u;
        blk[0] = uint8_t(dh & 0xFFu);
        blk[1] = uint8_t((dh >> 8) & 0xFFu);
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int q_lo = std::clamp(int(std::lround(src[b * 32 + j] * inv_d)) + 8, 0, 15);
            const int q_hi = std::clamp(int(std::lround(src[b * 32 + 16 + j] * inv_d)) + 8, 0, 15);
            blk[2 + j] = uint8_t((q_lo & 0xF) | ((q_hi & 0xF) << 4));
            deq_out[(size_t) (b * 32 + j)] = float(q_lo - 8) * d;
            deq_out[(size_t) (b * 32 + 16 + j)] = float(q_hi - 8) * d;
        }
    }
}

void test_bilinear_bf16_and_q4_parity() {
    constexpr int kReqs = 2;
    constexpr int kStrideD = 3;
    constexpr int kRank = 256;
    constexpr int kTopK = 16;
    constexpr int kVocab = 32;

    std::mt19937 rng(0x5A5A5A5Au);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<float> hsel(kReqs * kStrideD * kRank);
    std::vector<float> topval(kReqs * kStrideD * kTopK);
    std::vector<int32_t> toptok(kReqs * kStrideD * kTopK);
    for (float& x : hsel) x = dist(rng);
    for (float& x : topval) x = dist(rng) * 3.0f;
    for (int r = 0; r < kReqs * kStrideD; ++r) {
        for (int j = 0; j < kTopK; ++j) {
            toptok[size_t(r * kTopK + j)] = (j == 15) ? -1 : ((r * 3 + j) % kVocab);
        }
    }

    // Build BF16 & Q4_0 codebooks + exact dequantized FP32 tables for reference
    std::vector<uint16_t> pred_bf16(kVocab * kRank), succ_bf16(kVocab * kRank);
    std::vector<float> pred_bf16_ref(kVocab * kRank), succ_bf16_ref(kVocab * kRank);
    std::vector<uint8_t> pred_q4(size_t(kVocab) * size_t(kRank >> 5) * 18u);
    std::vector<uint8_t> succ_q4(size_t(kVocab) * size_t(kRank >> 5) * 18u);
    std::vector<float> pred_q4_ref(kVocab * kRank), succ_q4_ref(kVocab * kRank);

    std::vector<float> tmp_row(kRank), deq_row;
    for (int v = 0; v < kVocab; ++v) {
        for (int d = 0; d < kRank; ++d) tmp_row[(size_t) d] = dist(rng);
        for (int d = 0; d < kRank; ++d) {
            pred_bf16[size_t(v * kRank + d)] = f32_to_bf16(tmp_row[(size_t) d]);
            pred_bf16_ref[size_t(v * kRank + d)] = bf16_to_f32_ref(pred_bf16[size_t(v * kRank + d)]);
        }
        pack_q4_0_row(tmp_row.data(), kRank, pred_q4.data() + size_t(v) * size_t(kRank >> 5) * 18u, deq_row);
        std::copy(deq_row.begin(), deq_row.end(), pred_q4_ref.begin() + v * kRank);

        for (int d = 0; d < kRank; ++d) tmp_row[(size_t) d] = dist(rng);
        for (int d = 0; d < kRank; ++d) {
            succ_bf16[size_t(v * kRank + d)] = f32_to_bf16(tmp_row[(size_t) d]);
            succ_bf16_ref[size_t(v * kRank + d)] = bf16_to_f32_ref(succ_bf16[size_t(v * kRank + d)]);
        }
        pack_q4_0_row(tmp_row.data(), kRank, succ_q4.data() + size_t(v) * size_t(kRank >> 5) * 18u, deq_row);
        std::copy(deq_row.begin(), deq_row.end(), succ_q4_ref.begin() + v * kRank);
    }

    auto verify_mode = [&](bool cb_q4, float out_mult, float softcap, float draw_temp, const char* tag) {
        Df2BatchSelectorView view{};
        view.hsel = hsel.data();
        view.topval = topval.data();
        view.toptok = toptok.data();
        view.pred_cb = cb_q4 ? static_cast<const void*>(pred_q4.data()) : static_cast<const void*>(pred_bf16.data());
        view.succ_cb = cb_q4 ? static_cast<const void*>(succ_q4.data()) : static_cast<const void*>(succ_bf16.data());
        view.cb_q4 = cb_q4;
        view.n_reqs = kReqs;
        view.stride_d = kStrideD;
        view.rank = kRank;
        view.top_k = kTopK;
        view.vocab_size = kVocab;
        view.out_mult = out_mult;
        view.softcap = softcap;

        const auto& pref = cb_q4 ? pred_q4_ref : pred_bf16_ref;
        const auto& sref = cb_q4 ? succ_q4_ref : succ_bf16_ref;
        double max_err = 0.0;
        for (int req = 0; req < kReqs; ++req) {
            for (int st = 0; st < kStrideD; ++st) {
                const int prev = (req * 7 + st * 5) % kVocab;
                TreeNodeProposal got{};
                check(score_df2_bilinear_row(view, req, st, prev, draw_temp, got), tag);
                check(got.q_n == kTopK, "bilinear q_n == top_k");
                const size_t row = size_t(req * kStrideD + st);
                double sc[kTopK];
                double bv = -1e300;
                int bj = -1;
                for (int j = 0; j < kTopK; ++j) {
                    const int t = toptok[row * kTopK + size_t(j)];
                    if (t < 0 || t >= kVocab) {
                        sc[j] = -std::numeric_limits<double>::infinity();
                        continue;
                    }
                    double dot = 0.0;
                    for (int d = 0; d < kRank; ++d) {
                        dot += double(sref[size_t(t * kRank + d)]) *
                               (double(pref[size_t(prev * kRank + d)]) * double(hsel[row * kRank + size_t(d)]));
                    }
                    double s = double(topval[row * kTopK + size_t(j)]) * double(out_mult) + dot;
                    if (softcap > 0.0f) s = double(softcap) * std::tanh(s / double(softcap));
                    sc[j] = s;
                    if (bj < 0 || s > bv || (s == bv && t < toptok[row * kTopK + size_t(bj)])) {
                        bv = s;
                        bj = j;
                    }
                }
                double ref_p[kTopK]{};
                if (draw_temp > 0.0f) {
                    double z = 0.0;
                    for (int j = 0; j < kTopK; ++j) {
                        if (std::isfinite(sc[j])) {
                            ref_p[j] = std::exp((sc[j] - bv) / double(draw_temp));
                            z += ref_p[j];
                        }
                    }
                    for (int j = 0; j < kTopK; ++j) ref_p[j] /= z;
                } else {
                    ref_p[bj] = 1.0;
                }
                for (int j = 0; j < kTopK; ++j) {
                    check(got.q_ids[j] == toptok[row * kTopK + size_t(j)], "bilinear tok id match");
                    max_err = std::max(max_err, std::fabs(double(got.q_p[j]) - ref_p[j]));
                }
                check(got.q_p[15] == 0.0f, "invalid token -1 gets zero prob");
            }
        }
        check(max_err < 1e-6, tag);
        std::printf("[PASS] Bilinear parity %-20s max_err=%.3e\n", tag, max_err);
    };

    verify_mode(false, 1.0f, 0.0f, 0.6f, "BF16 T=0.6");
    verify_mode(false, 1.35f, 30.0f, 0.6f, "BF16 mult+softcap");
    verify_mode(false, 1.0f, 0.0f, 0.0f, "BF16 greedy");
    verify_mode(true, 1.0f, 0.0f, 0.6f, "Q4_0 T=0.6");
    verify_mode(true, 0.85f, 20.0f, 0.6f, "Q4_0 mult+softcap");
}

// ---------------------------------------------------------------------------
// 5. Cross-Lane Adaptive R=48 Planner + Env Parser Tests
// ---------------------------------------------------------------------------
void validate_tree16_invariants(const ResidualTree16Slot& slot, int expected_spine_n, const char* tag) {
    const PolyTreeSpec16& ts = slot.tree;
    check(ts.n >= expected_spine_n && ts.n <= 16, tag);
    check(ts.parent[0] == -1 && ts.depth[0] == 0 && ts.anc[0][0] == 0, tag);
    check(ts.max_branch_slot <= 2, tag);
    int ch_cnt[16]{};
    bool lin = true;
    for (int u = 1; u < ts.n; ++u) {
        const int p = ts.parent[u];
        check(p >= 0 && p < u, tag);
        if (p != u - 1) lin = false;
        ++ch_cnt[p];
        const int d = ts.depth[u];
        check(d == ts.depth[p] + 1 && d <= 7, tag);
        int cur = u;
        for (int k = d; k >= 0; --k) {
            check(ts.anc[u][k] == cur, tag);
            cur = (k > 0) ? ts.parent[cur] : -1;
        }
        // Check valid normalized TreeNodeProposal for every draft node u >= 1
        float psum = 0.0f;
        for (int j = 0; j < slot.prop[u].q_n; ++j) psum += slot.prop[u].q_p[j];
        check(slot.prop[u].q_n >= 1 && std::fabs(psum - 1.0f) < 1e-4f, tag);
    }
    check((ts.is_linear != 0) == lin, tag);
    // Branch parents must be subset of {0, 1}
    for (int u = 0; u < ts.n; ++u) {
        if (ch_cnt[u] >= 2) {
            check(u == 0 || u == 1, "branch parent subset of {0, 1}");
            check(ts.branch_slot[u] >= 0 && ts.branch_slot[u] < 2, tag);
        } else {
            check(ts.branch_slot[u] == -1, tag);
        }
    }
    // Siblings under the same parent must be strictly distinct (without replacement!)
    for (int p = 0; p < ts.n; ++p) {
        std::vector<int32_t> sib_toks;
        for (int u = p + 1; u < ts.n; ++u) {
            if (ts.parent[u] == p) sib_toks.push_back(slot.toks[u]);
        }
        std::sort(sib_toks.begin(), sib_toks.end());
        for (size_t i = 1; i < sib_toks.size(); ++i) {
            check(sib_toks[i] != sib_toks[i - 1], "siblings under same parent strictly distinct (WoR)");
        }
    }
}

void test_adaptive_planner_and_env_parser() {
    // Env parser quad-state + rollback tests
    check(parse_batch_mini_tree_env(nullptr) == -1, "env nullptr -> -1");
    check(parse_batch_mini_tree_env("") == -1, "env empty -> -1");
    check(parse_batch_mini_tree_env("   ") == -1, "env spaces -> -1");
    check(parse_batch_mini_tree_env("auto") == -1, "env auto -> -1");
    check(parse_batch_mini_tree_env("AUTO") == -1, "env AUTO -> -1");
    check(parse_batch_mini_tree_env("garbage") == -1, "env garbage -> -1");
    check(parse_batch_mini_tree_env("0") == 0, "env 0 -> 0");
    check(parse_batch_mini_tree_env("off") == 0, "env off -> 0");
    check(parse_batch_mini_tree_env("FALSE") == 0, "env FALSE -> 0");
    check(parse_batch_mini_tree_env(" no ") == 0, "env no -> 0");
    check(parse_batch_mini_tree_env("1") == 1, "env 1 -> 1");
    check(parse_batch_mini_tree_env("ON") == 1, "env ON -> 1");
    check(parse_batch_mini_tree_env("true") == 1, "env true -> 1");
    check(parse_batch_mini_tree_env("yes") == 1, "env yes -> 1");
    check(parse_batch_mini_tree_env("2") == 2, "env 2 -> 2");
    check(parse_batch_mini_tree_env("residual16") == 2, "env residual16 -> 2");
    check(parse_batch_mini_tree_env("TREE16") == 2, "env TREE16 -> 2");
    check(parse_batch_mini_tree_env(" leviathan ") == 2, "env leviathan -> 2");

    check(resolve_batch_mini_tree_mode(-1, false, false) == 0, "resolve auto off/off -> 0");
    check(resolve_batch_mini_tree_mode(-1, true, false) == 1, "resolve auto mini/off -> 1");
    check(resolve_batch_mini_tree_mode(-1, true, true) == 2, "resolve auto mini/res16 -> 2");
    check(resolve_batch_mini_tree_mode(0, true, true) == 0, "resolve explicit 0 overrides tier");
    check(resolve_batch_mini_tree_mode(1, false, true) == 1, "resolve explicit 1 overrides tier");
    check(resolve_batch_mini_tree_mode(2, false, false) == 2, "resolve explicit 2 overrides tier");

    check(parse_batch_tree16_m_override(nullptr) == 0, "m_override nullptr -> 0");
    check(parse_batch_tree16_m_override("") == 0, "m_override empty -> 0");
    check(parse_batch_tree16_m_override("0") == 0, "m_override 0 -> 0");
    check(parse_batch_tree16_m_override("-3") == 0, "m_override negative -> 0");
    check(parse_batch_tree16_m_override("1") == 4, "m_override 1 -> clamped 4");
    check(parse_batch_tree16_m_override("4") == 4, "m_override 4 -> 4");
    check(parse_batch_tree16_m_override("5") == 5, "m_override 5 -> 5");
    check(parse_batch_tree16_m_override("6") == 6, "m_override 6 -> 6");
    check(parse_batch_tree16_m_override("7") == 7, "m_override 7 -> 7");
    check(parse_batch_tree16_m_override("8") == 8, "m_override 8 -> 8");
    check(parse_batch_tree16_m_override("12") == 12, "m_override 12 -> 12");
    check(parse_batch_tree16_m_override("16") == 16, "m_override 16 -> 16");
    check(parse_batch_tree16_m_override("20") == 16, "m_override 20 -> clamped 16");
    check(parse_batch_tree16_m_override("12x") == 0, "m_override trailing junk -> 0");

    check(parse_batch_tree16_m_env(nullptr) == -1, "m_env nullptr -> -1");
    check(parse_batch_tree16_m_env("") == -1, "m_env empty -> -1");
    check(parse_batch_tree16_m_env(" \t\n") == -1, "m_env whitespace -> -1");
    check(parse_batch_tree16_m_env("0") == 0, "m_env 0 -> 0");
    check(parse_batch_tree16_m_env("1") == 4, "m_env 1 -> clamped 4");
    check(parse_batch_tree16_m_env(" 6 ") == 6, "m_env 6 -> 6");
    check(parse_batch_tree16_m_env("20") == 16, "m_env 20 -> clamped 16");
    check(parse_batch_tree16_m_env("12x") == 0, "m_env trailing junk -> 0");
    check(resolve_batch_tree16_m(-1, false, 0) == 0, "resolve_m auto tier=0 -> 0");
    check(resolve_batch_tree16_m(-1, false, 6) == 6, "resolve_m auto tier=6 -> 6");
    check(resolve_batch_tree16_m(-1, true, 6) == 0, "resolve_m force_m3 clears tier=6 -> 0");
    check(resolve_batch_tree16_m(0, false, 6) == 0, "resolve_m explicit 0 overrides tier=6");
    check(resolve_batch_tree16_m(8, true, 0) == 8, "resolve_m explicit 8 overrides force_m3 & tier=0");

    // Build synthetic C=4 batch with mixed confidence + live BF16 Df2BatchSelectorView
    constexpr int C = 4;
    constexpr int ND = 7;
    constexpr int K = 16;
    constexpr int R = 256;
    constexpr int V = 64;

    std::mt19937 gen(0xCAFEBABEu);
    std::uniform_real_distribution<float> udist(-0.4f, 0.4f);
    std::vector<float> hsel(C * ND * R);
    std::vector<float> topval(C * ND * K);
    std::vector<int32_t> toptok(C * ND * K);
    std::vector<uint16_t> pred_cb(V * R), succ_cb(V * R);
    for (float& x : hsel) x = udist(gen);
    for (uint16_t& x : pred_cb) x = f32_to_bf16(udist(gen));
    for (uint16_t& x : succ_cb) x = f32_to_bf16(udist(gen));
    for (int i = 0; i < C; ++i) {
        for (int s = 0; s < ND; ++s) {
            for (int j = 0; j < K; ++j) {
                toptok[size_t((i * ND + s) * K + j)] = (i * 11 + s * 3 + j) % V;
                topval[size_t((i * ND + s) * K + j)] = (j == 0) ? 2.5f : (1.5f - 0.1f * float(j));
            }
        }
    }
    Df2BatchSelectorView sel{};
    sel.hsel = hsel.data();
    sel.topval = topval.data();
    sel.toptok = toptok.data();
    sel.pred_cb = pred_cb.data();
    sel.succ_cb = succ_cb.data();
    sel.cb_q4 = false;
    sel.n_reqs = C;
    sel.stride_d = ND;
    sel.rank = R;
    sel.top_k = K;
    sel.vocab_size = V;
    sel.out_mult = 1.0f;
    sel.softcap = 0.0f;

    std::vector<int32_t> main_toks(C * ND);
    std::vector<int32_t> main_q_ids(C * ND * K);
    std::vector<float> main_q_p(C * ND * K, 0.0f);
    std::array<std::mt19937_64, C> slot_rngs = {
        std::mt19937_64(101), std::mt19937_64(202), std::mt19937_64(303), std::mt19937_64(404)};

    // Lane 0: very confident (q_main = 0.98) -> should yield budget!
    // Lanes 1, 2, 3: uncertain (q_main = 0.35, 0.45, 0.55) -> should receive branches!
    const float top0_p[C] = {0.985f, 0.35f, 0.45f, 0.55f};
    const float top1_p[C] = {0.985f, 0.40f, 0.45f, 0.50f};
    for (int i = 0; i < C; ++i) {
        for (int s = 0; s < ND; ++s) {
            const float p_main = (s == 0) ? top0_p[i] : top1_p[i];
            const float rem = 1.0f - p_main;
            const int32_t base = i * 16;
            main_toks[size_t(i * ND + s)] = base;
            for (int j = 0; j < K; ++j) {
                main_q_ids[size_t((i * ND + s) * K + j)] = (base + j) % V;
            }
            main_q_p[size_t((i * ND + s) * K + 0)] = p_main;
            main_q_p[size_t((i * ND + s) * K + 1)] = rem * 0.55f;
            main_q_p[size_t((i * ND + s) * K + 2)] = rem * 0.30f;
            main_q_p[size_t((i * ND + s) * K + 3)] = rem * 0.15f;
        }
    }

    std::vector<ResidualTree16LaneInput> lanes(C);
    for (int i = 0; i < C; ++i) {
        lanes[(size_t) i].anchor = i + 1;
        lanes[(size_t) i].main_toks = main_toks.data() + i * ND;
        lanes[(size_t) i].main_q_ids = main_q_ids.data() + i * ND * K;
        lanes[(size_t) i].main_q_p = main_q_p.data() + i * ND * K;
        lanes[(size_t) i].nd = ND;
        lanes[(size_t) i].q_stride_k = K;
        lanes[(size_t) i].max_nodes_cap = 16;
        lanes[(size_t) i].max_depth_cap = 7;
        lanes[(size_t) i].elig_idx = i;
        lanes[(size_t) i].draw_temp = 0.6f;
        lanes[(size_t) i].rng = &slot_rngs[(size_t) i];
    }

    std::vector<ResidualTree16Slot> out;
    build_batch_residual_trees16(lanes.data(), C, &sel, 48, out);
    check((int) out.size() == C, "planner output size == C");
    int total_n = 0;
    for (int i = 0; i < C; ++i) {
        validate_tree16_invariants(out[(size_t) i], 8, "R=48 mixed-confidence tree16");
        total_n += out[(size_t) i].tree.n;
    }
    check(total_n <= 48 && total_n > 32, "R=48 budget respected and branches added");
    check(out[0].tree.n == 8, "high-confidence lane 0 stays at 8-node spine (yields budget)");
    check(out[1].tree.n > out[0].tree.n, "low-confidence lane 1 gets extra branches over lane 0");
    std::printf("[PASS] Planner R=48 mixed-confidence: sizes=[%d, %d, %d, %d] sum=%d\n",
                (int) out[0].tree.n, (int) out[1].tree.n, (int) out[2].tree.n, (int) out[3].tree.n, total_n);

    // Budget == 32 (== sum_spine): must preserve full 8-node spines and add 0 branches
    std::vector<ResidualTree16Slot> out32;
    build_batch_residual_trees16(lanes.data(), C, &sel, 32, out32);
    for (int i = 0; i < C; ++i) {
        check(out32[(size_t) i].tree.n == 8 && out32[(size_t) i].tree.is_linear == 1,
              "R=32 preserves 8-node linear spines with zero branches");
    }

    // Null sel_view fallback: still adds root/depth-1 leaves safely, no continuations
    std::vector<ResidualTree16Slot> out_nosel;
    build_batch_residual_trees16(lanes.data(), C, nullptr, 48, out_nosel);
    int sum_nosel = 0;
    for (int i = 0; i < C; ++i) {
        validate_tree16_invariants(out_nosel[(size_t) i], 8, "null sel_view fallback");
        sum_nosel += out_nosel[(size_t) i].tree.n;
    }
    check(sum_nosel <= 48 && sum_nosel > 32, "null sel_view adds leaf branches safely");

    // Truncation safety: max_nodes_cap = 1, max_nodes_cap = 5, nd = 2, slot_rng = nullptr
    auto lanes_trunc = lanes;
    lanes_trunc[0].max_nodes_cap = 1;
    lanes_trunc[0].nd = 0;
    lanes_trunc[1].max_nodes_cap = 5;
    lanes_trunc[1].nd = 4;
    lanes_trunc[2].nd = 2;
    lanes_trunc[2].max_nodes_cap = 10;
    lanes_trunc[2].max_depth_cap = 2;
    lanes_trunc[3].rng = nullptr;
    std::vector<ResidualTree16Slot> out_trunc;
    build_batch_residual_trees16(lanes_trunc.data(), C, &sel, 48, out_trunc);
    check(out_trunc[0].tree.n == 1 && out_trunc[0].tree.is_linear == 1, "trunc lane0 cap=1");
    check(out_trunc[1].tree.n == 5, "trunc lane1 cap=5 respected");
    check(out_trunc[2].tree.n >= 3 && out_trunc[2].tree.n <= 10, "trunc lane2 nd=2 respected");
    for (int u = 0; u < out_trunc[2].tree.n; ++u) {
        check(out_trunc[2].tree.depth[u] <= 2, "trunc lane2 depth <= nd");
    }
    check(out_trunc[3].tree.n == 8 && out_trunc[3].tree.is_linear == 1, "null slot_rng stays linear");
    for (int i = 0; i < C; ++i) {
        const int sp = std::min({lanes_trunc[(size_t) i].nd + 1, 8, lanes_trunc[(size_t) i].max_nodes_cap});
        validate_tree16_invariants(out_trunc[(size_t) i], sp, "truncated tree16");
    }

    // Fixed-slot-budget unified marginal-gain planner: slot_budget = 4 (R=16), 6 (R=24), 7 (R=28)
    for (int sb : {4, 6, 7}) {
        // Lane 0: high-confidence (q0=0.98, q1..q6=0.97) -> pure linear spine of length sb
        // Lanes 1..3: low-confidence (q0=0.40, q1=0.55) -> drops dead spine tail & allocates residual branches
        std::vector<int32_t> sb_toks(C * ND);
        std::vector<int32_t> sb_q_ids(C * ND * K);
        std::vector<float> sb_q_p(C * ND * K, 0.0f);
        std::array<std::mt19937_64, C> sb_rngs = {
            std::mt19937_64(501 + sb), std::mt19937_64(602 + sb),
            std::mt19937_64(703 + sb), std::mt19937_64(804 + sb)};
        for (int i = 0; i < C; ++i) {
            for (int s = 0; s < ND; ++s) {
                const int32_t base = i * 16;
                sb_toks[size_t(i * ND + s)] = base;
                for (int j = 0; j < K; ++j) sb_q_ids[size_t((i * ND + s) * K + j)] = (base + j) % V;
                if (i == 0) {
                    const float p_main = (s == 0) ? 0.98f : 0.97f;
                    const float rem = 1.0f - p_main;
                    sb_q_p[size_t((i * ND + s) * K + 0)] = p_main;
                    sb_q_p[size_t((i * ND + s) * K + 1)] = rem * 0.55f;
                    sb_q_p[size_t((i * ND + s) * K + 2)] = rem * 0.30f;
                    sb_q_p[size_t((i * ND + s) * K + 3)] = rem * 0.15f;
                } else if (s == 0) {
                    // Uncertain depth-0 with strong runner-up (top1_w = 0.75 -> R2_0 gain = 0.240 > Spine[3])
                    sb_q_p[size_t((i * ND + s) * K + 0)] = 0.44f;
                    sb_q_p[size_t((i * ND + s) * K + 1)] = 0.42f;
                    sb_q_p[size_t((i * ND + s) * K + 2)] = 0.10f;
                    sb_q_p[size_t((i * ND + s) * K + 3)] = 0.04f;
                } else {
                    // Diffuse deeper steps (collision prob = 0.25 -> a_step = 0.565)
                    sb_q_p[size_t((i * ND + s) * K + 0)] = 0.25f;
                    sb_q_p[size_t((i * ND + s) * K + 1)] = 0.25f;
                    sb_q_p[size_t((i * ND + s) * K + 2)] = 0.25f;
                    sb_q_p[size_t((i * ND + s) * K + 3)] = 0.25f;
                }
            }
        }
        std::vector<ResidualTree16LaneInput> sb_lanes(C);
        for (int i = 0; i < C; ++i) {
            sb_lanes[(size_t) i].anchor = i + 1;
            sb_lanes[(size_t) i].main_toks = sb_toks.data() + i * ND;
            sb_lanes[(size_t) i].main_q_ids = sb_q_ids.data() + i * ND * K;
            sb_lanes[(size_t) i].main_q_p = sb_q_p.data() + i * ND * K;
            sb_lanes[(size_t) i].nd = ND;
            sb_lanes[(size_t) i].q_stride_k = K;
            sb_lanes[(size_t) i].max_nodes_cap = 16;
            sb_lanes[(size_t) i].max_depth_cap = 7;
            sb_lanes[(size_t) i].elig_idx = i;
            sb_lanes[(size_t) i].draw_temp = 0.6f;
            sb_lanes[(size_t) i].rng = &sb_rngs[(size_t) i];
        }

        std::vector<ResidualTree16Slot> out_sb;
        const int tot_sb = build_batch_residual_trees16(sb_lanes.data(), C, &sel, C * sb, out_sb, sb);
        check(tot_sb == C * sb, "fixed slot_budget total rows == C * slot_budget");

        // High-confidence lane 0 -> pure sb-node linear spine
        validate_tree16_invariants(out_sb[0], sb, "slot_budget high-conf linear spine");
        check(out_sb[0].tree.n == sb && out_sb[0].tree.is_linear == 1 && out_sb[0].tree.max_branch_slot == 0,
              "high-conf lane picks pure linear spine of length slot_budget");

        // Low-confidence lanes 1..3 -> non-linear residual tree of exact length sb with preserved WOR sibling order
        for (int i = 1; i < C; ++i) {
            const auto& sl = out_sb[(size_t) i];
            validate_tree16_invariants(sl, 2, "slot_budget low-conf residual tree");
            check(sl.tree.n == sb && sl.tree.is_linear == 0, "low-conf lane allocates residual branches with exact n==sb");
            const int max_bslots = (sb == 4) ? 1 : 2;
            check(sl.tree.max_branch_slot <= max_bslots, "low-conf lane max_branch_slot within cap");
            for (int u = 0; u < sl.tree.n; ++u) {
                check(sl.tree.depth[u] <= sb - 1, "low-conf lane depth <= sb - 1");
                if (sl.tree.branch_slot[u] >= 0) check(sl.tree.branch_slot[u] <= 1, "branch_slot in {0, 1}");
            }
            // Verify root 0 branches (R2_0 replaces dead spine tail) and WOR sibling order is preserved
            int root_children = 0;
            for (int par : {0, 1}) {
                std::vector<int> ch;
                for (int u = par + 1; u < sl.tree.n; ++u) {
                    if (sl.tree.parent[u] == par) ch.push_back(u);
                }
                if (par == 0) root_children = (int) ch.size();
                if (ch.size() >= 2) {
                    const int32_t exp_first = sb_toks[size_t(i * ND + par)];
                    check(sl.toks[ch[0]] == exp_first, "first DFS child is main spine token");
                    for (size_t m = 1; m < ch.size(); ++m) {
                        const auto& pm = sl.prop[ch[m]];
                        for (size_t prev = 0; prev < m; ++prev) {
                            const int32_t prev_tok = sl.toks[ch[prev]];
                            float prev_prob = 0.0f;
                            for (int j = 0; j < pm.q_n; ++j) {
                                if (pm.q_ids[j] == prev_tok) prev_prob += pm.q_p[j];
                            }
                            check(prev_prob == 0.0f, "WOR sibling m strictly excludes all prior siblings 0..m-1");
                        }
                    }
                }
            }
            check(root_children >= 2, "low-conf lane allocates R2_0 under root 0");
        }
        std::printf("[PASS] Fixed slot_budget=%d (R=%d): lane0=linear(%d), lane1=branch(n=%d, bslots=%d)\n",
                    sb, tot_sb, (int) out_sb[0].tree.n, (int) out_sb[1].tree.n, (int) out_sb[1].tree.max_branch_slot);
    }
    // Greedy mini-tree preservation resolver across all 5 combinations
    check(resolve_batch_mini_tree_greedy_enabled(-1, 2, true),   "default Ultra preserves greedy mini-tree");
    check(resolve_batch_mini_tree_greedy_enabled(-1, 1, true),   "FORCE_M3=1 / Pro keeps greedy mini-tree");
    check(!resolve_batch_mini_tree_greedy_enabled(-1, 0, false), "AUTOTUNE=0 disables greedy mini-tree");
    check(!resolve_batch_mini_tree_greedy_enabled(0, 0, true),   "explicit =0 disables greedy mini-tree");
    check(!resolve_batch_mini_tree_greedy_enabled(2, 2, true),   "explicit =2 keeps legacy opt-in");
    std::printf("[PASS] Planner R=32 / null-sel / rem_new-truncation / env-parser checks\n");
}

// ---------------------------------------------------------------------------
// 6. Cross-Lane Fixed-R=16 Waterfill (slot_budget=4, xlane_max_m=5) + Calibrated a_step & kContDecay=0.90
// ---------------------------------------------------------------------------
void test_cross_lane_fixed_r16_waterfill() {
    constexpr int C = 4;
    constexpr int ND = 4;
    constexpr int K = 16;
    constexpr int R = 256;
    constexpr int V = 64;

    // Build deterministic selector view whose bilinear row for step 1 gives a peaked continuation (top1 ~ 0.95)
    std::vector<float> hsel(C * ND * R, 0.0f);
    std::vector<float> topval(C * ND * K, 0.0f);
    std::vector<int32_t> toptok(C * ND * K, 0);
    std::vector<uint16_t> pred_cb(V * R, f32_to_bf16(0.0f));
    std::vector<uint16_t> succ_cb(V * R, f32_to_bf16(0.0f));
    for (int i = 0; i < C; ++i) {
        for (int s = 0; s < ND; ++s) {
            for (int j = 0; j < K; ++j) {
                toptok[size_t((i * ND + s) * K + j)] = (i * 12 + s * 2 + j) % V;
                topval[size_t((i * ND + s) * K + j)] = (j == 0) ? 4.0f : -2.0f;
            }
        }
    }
    Df2BatchSelectorView sel{};
    sel.hsel = hsel.data();
    sel.topval = topval.data();
    sel.toptok = toptok.data();
    sel.pred_cb = pred_cb.data();
    sel.succ_cb = succ_cb.data();
    sel.cb_q4 = false;
    sel.n_reqs = C;
    sel.stride_d = ND;
    sel.rank = R;
    sel.top_k = K;
    sel.vocab_size = V;
    sel.out_mult = 1.0f;
    sel.softcap = 0.0f;

    // Lanes 0, 1: high-confidence (0.98) -> want 5-node linear spines
    // Lanes 2, 3: low-confidence (diffuse) -> drop to 3 nodes so lanes 0, 1 reach 5 (shape [5, 5, 3, 3], sum=16)
    std::vector<int32_t> main_toks(C * ND);
    std::vector<int32_t> main_q_ids(C * ND * K);
    std::vector<float> main_q_p(C * ND * K, 0.0f);
    for (int i = 0; i < C; ++i) {
        for (int s = 0; s < ND; ++s) {
            const int32_t base = i * 16;
            main_toks[size_t(i * ND + s)] = base;
            for (int j = 0; j < K; ++j) main_q_ids[size_t((i * ND + s) * K + j)] = (base + j) % V;
            if (i < 2) {
                main_q_p[size_t((i * ND + s) * K + 0)] = 0.98f;
                main_q_p[size_t((i * ND + s) * K + 1)] = 0.01f;
                main_q_p[size_t((i * ND + s) * K + 2)] = 0.01f;
            } else {
                // Diffuse 8-way uniform (collision prob = 0.125, low marginal gain)
                for (int j = 0; j < 8; ++j) main_q_p[size_t((i * ND + s) * K + j)] = 0.125f;
            }
        }
    }

    std::array<std::mt19937_64, C> rngs = {
        std::mt19937_64(9001), std::mt19937_64(9002), std::mt19937_64(9003), std::mt19937_64(9004)};
    std::vector<ResidualTree16LaneInput> lanes(C);
    for (int i = 0; i < C; ++i) {
        lanes[(size_t) i].anchor = i + 1;
        lanes[(size_t) i].main_toks = main_toks.data() + i * ND;
        lanes[(size_t) i].main_q_ids = main_q_ids.data() + i * ND * K;
        lanes[(size_t) i].main_q_p = main_q_p.data() + i * ND * K;
        lanes[(size_t) i].nd = ND;
        lanes[(size_t) i].q_stride_k = K;
        lanes[(size_t) i].max_nodes_cap = 16;
        lanes[(size_t) i].max_depth_cap = ND;
        lanes[(size_t) i].elig_idx = i;
        lanes[(size_t) i].draw_temp = 0.6f;
        lanes[(size_t) i].rng = &rngs[(size_t) i];
    }

    std::vector<ResidualTree16Slot> out;
    const int tot = build_batch_residual_trees16(lanes.data(), C, &sel, 16, out, /*slot_budget=*/4, /*xlane_max_m=*/5);
    check(tot == 16, "xlane R=16 total rows == 16");
    check((int) out.size() == C, "xlane R=16 output size == 4");
    int sum_n = 0;
    for (int i = 0; i < C; ++i) {
        const int ni = (int) out[(size_t) i].tree.n;
        sum_n += ni;
        check(ni >= 3 && ni <= 5, "xlane R=16 n_i in [3, 5]");
        validate_tree16_invariants(out[(size_t) i], 2, "xlane R=16 tree16 invariants");
    }
    check(sum_n == 16, "xlane R=16 sum(n_i) == 16");
    check(out[0].tree.n == 5 && out[1].tree.n == 5, "high-conf lanes 0,1 expand to 5 nodes");
    check(out[2].tree.n == 3 && out[3].tree.n == 3, "low-conf lanes 2,3 yield budget down to floor 3");

    // Uniform fallback when xlane_max_m == 0 stays strictly (4, 4, 4, 4).
    {
        auto rngs_u = std::array<std::mt19937_64, C>{
            std::mt19937_64(9001), std::mt19937_64(9002), std::mt19937_64(9003), std::mt19937_64(9004)};
        auto lanes_u = lanes;
        for (int i = 0; i < C; ++i) lanes_u[(size_t) i].rng = &rngs_u[(size_t) i];
        std::vector<ResidualTree16Slot> out_u;
        const int tot_u = build_batch_residual_trees16(lanes_u.data(), C, &sel, 16, out_u, /*slot_budget=*/4, /*xlane_max_m=*/0);
        check(tot_u == 16, "uniform xlane=0 total rows == 16");
        for (int i = 0; i < C; ++i) check(out_u[(size_t) i].tree.n == 4, "uniform xlane=0 keeps exact n_i == 4");
    }

    // F_{j-1}-measurability invariance under cross-lane waterfill:
    // Mutating future spine tokens main_toks[2] and main_toks[3] (drawn at F_2 / F_3) MUST NEVER change
    // any lane's topology or node counts!
    {
        auto toks_alt = main_toks;
        for (int i = 0; i < C; ++i) {
            toks_alt[size_t(i * ND + 2)] = (i * 16 + 1) % V;
            toks_alt[size_t(i * ND + 3)] = (i * 16 + 2) % V;
        }
        auto rngs_a = std::array<std::mt19937_64, C>{
            std::mt19937_64(9001), std::mt19937_64(9002), std::mt19937_64(9003), std::mt19937_64(9004)};
        auto lanes_a = lanes;
        for (int i = 0; i < C; ++i) {
            lanes_a[(size_t) i].main_toks = toks_alt.data() + i * ND;
            lanes_a[(size_t) i].rng = &rngs_a[(size_t) i];
        }
        std::vector<ResidualTree16Slot> out_a;
        const int tot_a = build_batch_residual_trees16(lanes_a.data(), C, &sel, 16, out_a, 4, 5);
        check(tot_a == tot, "xlane F_{j-1} invariance: total rows unchanged");
        for (int i = 0; i < C; ++i) {
            check(out_a[(size_t) i].tree.n == out[(size_t) i].tree.n, "xlane F_{j-1} invariance: n_i unchanged");
            check(out_a[(size_t) i].tree.is_linear == out[(size_t) i].tree.is_linear, "xlane F_{j-1} invariance: shape unchanged");
            for (int u = 0; u < out[(size_t) i].tree.n; ++u) {
                check(out_a[(size_t) i].tree.parent[u] == out[(size_t) i].tree.parent[u], "xlane F_{j-1} invariance: parent unchanged");
            }
        }
    }

    // Calibrated kContDecay == 0.90f check:
    // Lane with R2_0 gain = (1 - a0) * top1_w = 0.3004 * 0.80 = 0.24032 and peaked R2_1 continuation (top1 ~ 0.9999):
    //   kContDecay = 0.90 -> R2_1 gain = 0.24032 * 0.90 = 0.2163 > Spine[3] (0.6996 * 0.54 * 0.54 = 0.2040)!
    //   (Under old kContDecay = 0.72, R2_1 gain would be 0.1730 < 0.2040 and Spine[3] would win instead!)
    {
        std::vector<int32_t> kt_toks(ND, 0);
        std::vector<int32_t> kt_q_ids(ND * K, 0);
        std::vector<float> kt_q_p(ND * K, 0.0f);
        // step 0: q0 = {0: 0.5, 1: 0.4, 2: 0.1} -> col = 0.42, a0 = 0.6996, (1-a0)=0.3004, top1_w=0.8 -> R2_0 = 0.24032
        kt_q_ids[0] = 0; kt_q_ids[1] = 1; kt_q_ids[2] = 2;
        kt_q_p[0] = 0.5f; kt_q_p[1] = 0.4f; kt_q_p[2] = 0.1f;
        // steps 1..3: 6-way uniform -> col = 1/6 = 0.1667 -> a_s = 0.46 + 0.42/6 = 0.53 -> Spine[3] = 0.6996*0.53*0.53 = 0.1965
        // and D1_0 = 0.6996 * 0.47 * (1/5) = 0.0658; R3_0 <= 0.3004 * (0.1/0.5) * 1.0 = 0.0601 (if R2_0 drew 1).
        for (int s = 1; s < ND; ++s) {
            for (int j = 0; j < 6; ++j) {
                kt_q_ids[size_t(s * K + j)] = 10 + j;
                kt_q_p[size_t(s * K + j)] = 1.0f / 6.0f;
            }
            kt_toks[(size_t) s] = 10;
        }
        // Pick a seed where R2_0 draws token 1 (prob 0.8), so R3_0 = 0.0601 < Spine[3] = 0.1965 < R2_1 = 0.2163.
        bool verified_r2_1 = false;
        for (uint64_t seed = 1; seed <= 32; ++seed) {
            std::mt19937_64 r_k(seed);
            ResidualTree16LaneInput li{};
            li.anchor = 1;
            li.main_toks = kt_toks.data();
            li.main_q_ids = kt_q_ids.data();
            li.main_q_p = kt_q_p.data();
            li.nd = ND;
            li.q_stride_k = K;
            li.max_nodes_cap = 16;
            li.max_depth_cap = ND;
            li.elig_idx = 0;
            li.draw_temp = 0.6f;
            li.rng = &r_k;
            std::vector<ResidualTree16Slot> out_k;
            build_batch_residual_trees16(&li, 1, &sel, 5, out_k, /*slot_budget=*/5, /*xlane_max_m=*/0);
            const auto& sl = out_k[0];
            validate_tree16_invariants(sl, 2, "kContDecay=0.90 tree16");
            // Find second child of root (R2_0) and check if it drew token 1 and got R2_1 child!
            int root_seen = 0;
            int r2_node = -1;
            for (int u = 1; u < sl.tree.n; ++u) {
                if (sl.tree.parent[u] == 0) {
                    if (root_seen == 1) r2_node = u;
                    ++root_seen;
                }
            }
            if (r2_node > 0 && sl.toks[r2_node] == 1) {
                bool has_r2_1 = false;
                for (int u = r2_node + 1; u < sl.tree.n; ++u) {
                    if (sl.tree.parent[u] == r2_node) has_r2_1 = true;
                }
                check(has_r2_1, "kContDecay=0.90f promotes R2_1 continuation over Spine[3]");
                verified_r2_1 = true;
                break;
            }
        }
        check(verified_r2_1, "verified kContDecay=0.90f continuation priority");
    }

    // Truncation test: lane 3 capped to max_nodes_cap=1 -> remaining 3 lanes reach [5, 5, 5] (sum=16)
    {
        auto lanes_cap = lanes;
        lanes_cap[3].max_nodes_cap = 1;
        lanes_cap[3].nd = 0;
        auto rngs_c = std::array<std::mt19937_64, C>{
            std::mt19937_64(9101), std::mt19937_64(9102), std::mt19937_64(9103), std::mt19937_64(9104)};
        for (int i = 0; i < C; ++i) lanes_cap[(size_t) i].rng = &rngs_c[(size_t) i];
        std::vector<ResidualTree16Slot> out_c;
        const int tot_c = build_batch_residual_trees16(lanes_cap.data(), C, &sel, 16, out_c, 4, 5);
        check(tot_c == 16 && out_c[3].tree.n == 1 && out_c[0].tree.n == 5 && out_c[1].tree.n == 5 && out_c[2].tree.n == 5,
              "xlane R=16 redistributes truncated slot budget to [5, 5, 5, 1]");
    }
    std::printf("[PASS] Cross-lane fixed-R=16 waterfill (sizes=[%d,%d,%d,%d], F_{j-1} invariant, kContDecay=0.90)\n",
                (int) out[0].tree.n, (int) out[1].tree.n, (int) out[2].tree.n, (int) out[3].tree.n);
}

}  // namespace

int main() {
    test_exact_rational_tvd_zero();
    test_slot_budget_filtration_exactness();
    test_live_verifier_boundaries();
    test_monte_carlo_chi2_t06();
    test_bilinear_bf16_and_q4_parity();
    test_adaptive_planner_and_env_parser();
    test_cross_lane_fixed_r16_waterfill();
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_tree_leviathan_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("poly_tree_leviathan_test: ALL PASSED\n");
    return 0;
}
