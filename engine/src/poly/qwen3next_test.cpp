// No GPU or model required: the column Qwen3Next takes out of a file's fused beta/alpha projection, for every value
// head.  Nothing in a qwen3next GGUF says which column is which, so a wrong one is a wrong answer and not an error;
// this checks ba_column() against what llama.cpp's graph does with the same projection, which it does in three steps
// (third_party/strata-llama/src/models/qwen3next.cpp): reshape the [n_embd, 2 * v_heads] result to
// [k_heads, 2 * v_heads / k_heads], view the first v_heads / k_heads of the last axis as beta and the rest as alpha,
// and make each contiguous before reading it as [v_heads].  The steps are replayed here on labelled columns, so the
// answer comes from the graph and not from the formula under test.
#include "qwen3next.hpp"

#include <cstdio>
#include <vector>

using namespace strata::poly;

namespace {

// The columns llama.cpp's three steps leave in beta[h] and alpha[h], for a model with k_heads key heads of per_head
// value heads each.  The projection's columns are numbered as the file stores them, 0 .. 2 * v_heads - 1.
void graph(int64_t k_heads, int64_t per_head, std::vector<int64_t>& beta, std::vector<int64_t>& alpha) {
    const int64_t group = 2 * per_head;
    beta.assign((size_t) (k_heads * per_head), -1);
    alpha.assign((size_t) (k_heads * per_head), -1);
    for (int64_t g = 0; g < k_heads; ++g)
        for (int64_t j = 0; j < per_head; ++j) {
            // ggml_reshape_4d(..., group, k_heads, ...): the last axis is the fastest, so the group's columns are
            // the file's g * group .. g * group + group - 1.  ggml_view_4d takes the first half of it for beta and,
            // from per_head elements in, the second for alpha; ggml_cont then lays the view out in (g, j) order,
            // which is the [v_heads] the graph reads.
            beta[(size_t) (g * per_head + j)] = g * group + j;
            alpha[(size_t) (g * per_head + j)] = g * group + per_head + j;
        }
}

}  // namespace

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::printf("  not so: %s\n", why);
            ++bad;
        }
    };

    // Qwen3-Next 80B-A3B's own geometry, measured in its file: ssm.group_count 16 key heads, ssm.time_step_rank
    // 32 value heads, so 2 of them to a key head.  The others are the shapes a qwen3next file could have: one
    // value head to a key head, and groups of 4 and 8, and one key head alone, where an index that only works at
    // 2 would still pass the model's own case.
    const int64_t shapes[][2] = {{16, 2}, {16, 1}, {16, 4}, {8, 8}, {1, 2}, {1, 1}};
    for (const auto& s : shapes) {
        const int64_t k_heads = s[0], per_head = s[1], v_heads = k_heads * per_head;
        std::vector<int64_t> want_b, want_a;
        graph(k_heads, per_head, want_b, want_a);
        char what[96];
        std::snprintf(what, sizeof what, "%lld key heads of %lld value heads", (long long) k_heads,
                      (long long) per_head);
        for (int64_t h = 0; h < v_heads; ++h) {
            check(ba_column(h, per_head, false) == want_b[(size_t) h], what);
            check(ba_column(h, per_head, true) == want_a[(size_t) h], what);
        }
        // The two halves are the file's columns once each: nothing read twice, nothing left out.  A half that took
        // the neighbouring key head's columns would keep this true only by luck, so it is checked beside the above.
        std::vector<char> seen((size_t) (2 * v_heads), 0);
        for (int64_t h = 0; h < v_heads; ++h) {
            for (bool a : {false, true}) {
                const int64_t c = ba_column(h, per_head, a);
                check(c >= 0 && c < 2 * v_heads, "a column outside the projection");
                check(!seen[(size_t) c], "a column read twice");
                seen[(size_t) c] = 1;
            }
        }
        for (char c : seen) check(c != 0, "a column of the projection left out");
        // beta and alpha of one value head sit in that head's key group, per_head apart: the graph's split.
        for (int64_t h = 0; h < v_heads; ++h) {
            const int64_t b = ba_column(h, per_head, false), a = ba_column(h, per_head, true);
            check(a - b == per_head, "beta and alpha of one value head are not a group apart");
            check(b / (2 * per_head) == a / (2 * per_head), "beta and alpha of one value head are in different groups");
            check(b / (2 * per_head) == h / per_head, "a value head read from another key head's group");
        }
    }

    std::printf("%s\n", bad ? "poly_qwen3next_ba_test: FAILED" : "poly_qwen3next_ba_test: ok");
    return bad ? 1 : 0;
}
