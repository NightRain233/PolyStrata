// src/poly/engine_async_rank.hpp - internal definition of Engine::AsyncRank shared between
// engine.cpp (follow() / ~Engine()) and engine_mirror_stage.cpp (async swap ranker methods).
#pragma once

#include "engine.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::poly {

struct Engine::AsyncRank {
    struct PickEntry {
        int il = -1, e = 0;
        float recent = 0.f;
        int64_t prior = 0;
    };
    struct Scratch {
        std::vector<std::vector<PickEntry>> cand;
        std::vector<std::vector<PickEntry>> vict;
        std::vector<std::vector<PickEntry>> once;
        std::vector<size_t> trade_at;
        std::vector<size_t> once_at;
        std::vector<size_t> vict_at;
    };

    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable done_cv;
    std::thread worker;
    bool quit = false;
    std::atomic<uint64_t> latest_req_seq{0};

    // Latest-request scalar metadata (protected by mu; never cleared on swap so take_async_rank can fast-fail).
    uint64_t req_seq = 0;
    int latest_slots = 0;
    int latest_written[2] = {0, 0};
    int latest_n_free = 0;
    int latest_n_trade = 0;
    bool latest_direct_bulk = false;

    // Mailbox payload (protected by mu; overwritten non-blockingly by kick_async_rank, swapped to work_* by worker).
    int pending_slots = 0;
    int pending_written[2] = {0, 0};
    int pending_n_free = 0;
    int pending_n_trade = 0;
    bool pending_direct_bulk = false;
    std::vector<float> pending_recent_in;
    std::vector<uint8_t> pending_resident;
    std::vector<uint8_t> pending_coming;
    std::vector<int> pending_trade;

    // Worker-private buffers (touched only by worker thread outside mu; swapped under mu).
    int work_slots = 0;
    int work_written[2] = {0, 0};
    int work_n_free = 0;
    int work_n_trade = 0;
    bool work_direct_bulk = false;
    std::vector<float> work_recent_in;
    std::vector<uint8_t> work_resident;
    std::vector<uint8_t> work_coming;
    std::vector<int> work_trade;
    std::vector<float> work_done_recent[2];
    std::vector<SwapPair> work_result[2];

    // Published latest completed result (protected by mu; read by take_async_rank under mu).
    uint64_t done_seq = 0;
    int done_slots = 0;
    int done_written[2] = {0, 0};
    int done_n_free = 0;
    int done_n_trade = 0;
    bool done_direct_bulk = false;
    std::vector<uint8_t> done_resident;
    std::vector<uint8_t> done_coming;
    std::vector<float> done_recent[2];
    std::vector<SwapPair> done_result[2];
    Scratch worker_scratch;
    Scratch main_scratch;
    std::vector<uint8_t> main_resident;
    std::vector<SwapPair> main_pairs;
};

}  // namespace strata::poly
