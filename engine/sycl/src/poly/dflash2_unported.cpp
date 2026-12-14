// engine/sycl/src/poly/dflash2_unported.cpp - Qwen4's DFlash2 drafter (src/poly/dflash2_poly.cu) is not on SYCL yet.
//
// load() refuses, so --draft-model with a Qwen4 file stops at load with the reason (qwen4.cpp's load_drafter() turns a
// failed load into an error), and no other member is reached: those stop the run with their name, as unported.cpp's
// entry points do.  Inkling 2's drafter is a different one (inkling_draft.cpp).
#include "poly/dflash2_poly.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::poly {
namespace {
[[noreturn]] void unported(const char* what) {
    std::fprintf(stderr, "strata-poly sycl: no SYCL code for DFlash2Drafter::%s yet\n", what);
    std::fflush(stderr);
    std::_Exit(3);
}
}  // namespace

DFlash2Drafter::DFlash2Drafter() = default;
DFlash2Drafter::~DFlash2Drafter() = default;

bool DFlash2Drafter::load(const std::string&, int, std::string& err, const LoadOptions&) {
    err = "the DFlash2 drafter of this model (dflash2_poly.cu) is not supported on SYCL yet";
    return false;
}
bool DFlash2Drafter::validate_taps(int, std::string&) const { unported("validate_taps"); }
bool DFlash2Drafter::bind_device_embed(const void*, uint32_t, int64_t, std::string&) { unported("bind_device_embed"); }
bool DFlash2Drafter::bind_embed_fn(EmbedFn, std::string&) { unported("bind_embed_fn"); }
bool DFlash2Drafter::bind_host_embed(HostEmbedFn, std::string&) { unported("bind_host_embed"); }
bool DFlash2Drafter::bind_head(const void*, uint32_t, int64_t, const std::vector<int32_t>&, std::string&, float) {
    unported("bind_head");
}
void DFlash2Drafter::reset() { unported("reset"); }
bool DFlash2Drafter::context(const float*, int64_t, int64_t, std::string&) { unported("context"); }
bool DFlash2Drafter::context_async(const float*, int64_t, int64_t, std::string&) { unported("context_async"); }
bool DFlash2Drafter::context_wait(std::string&) { unported("context_wait"); }
bool DFlash2Drafter::prepare(const float*, std::string&) { unported("prepare"); }
bool DFlash2Drafter::draft(const float*, int, int64_t, int32_t, int32_t*, float*, std::string&) { unported("draft"); }
bool DFlash2Drafter::draft_launch(const float*, int, int64_t, int32_t, std::string&) { unported("draft_launch"); }
bool DFlash2Drafter::draft_finish(int32_t*, float*, std::string&) { unported("draft_finish"); }
void DFlash2Drafter::set_max_drafts(int) { unported("set_max_drafts"); }
int DFlash2Drafter::max_drafts() const { unported("max_drafts"); }
void DFlash2Drafter::set_graphs_enabled(bool) { unported("set_graphs_enabled"); }
bool DFlash2Drafter::loaded() const { return false; }
bool DFlash2Drafter::bound() const { return false; }
const DFlash2Drafter::Config& DFlash2Drafter::config() const { unported("config"); }
DFlash2Drafter::WeightQuant DFlash2Drafter::weight_quant() const { unported("weight_quant"); }
const char* DFlash2Drafter::weight_quant_name() const { unported("weight_quant_name"); }
bool DFlash2Drafter::codebook_q4() const { return false; }
int DFlash2Drafter::device() const { unported("device"); }
uint64_t DFlash2Drafter::vram_bytes() const { return 0; }
float* DFlash2Drafter::landing() const { unported("landing"); }
void* DFlash2Drafter::stream() const { unported("stream"); }
bool DFlash2Drafter::debug_final_hidden(std::vector<float>&, std::string&) { unported("debug_final_hidden"); }
bool DFlash2Drafter::debug_topk(std::vector<int32_t>&, std::vector<float>&, std::string&) { unported("debug_topk"); }
void DFlash2Drafter::tap_hc_mean(const float*, float*, int64_t, int, int, int, void*) { unported("tap_hc_mean"); }
void DFlash2Drafter::tap_copy_rows(const float*, int64_t, float*, int64_t, int, int, void*) {
    unported("tap_copy_rows");
}
bool DFlash2Drafter::warm_commit(std::string&) { unported("warm_commit"); }
bool DFlash2Drafter::commit_after(void*, const float*, int, int64_t, std::string&) { unported("commit_after"); }
void DFlash2Drafter::wait_early_commit(void*) { unported("wait_early_commit"); }
bool DFlash2Drafter::early_commit_sync(std::string&) { unported("early_commit_sync"); }

}  // namespace strata::poly
