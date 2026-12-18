#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>

namespace hf {

struct Exl3Linear;

// Opt-in two-stage LM-head screen (ROCm/plasm OPT-GEMM-04):
//   Stage 1: 2-bit Lloyd-Max (group=128, levels {-1.5,-0.5,+0.5,+1.5} * fp16 scale)
//            screen over all N rows with quantized x_rot, exact GPU top-K selection.
//   Stage 2: exact EXL3 rescore of the unique 128-col blocks containing top-K candidates.
// Built only when NEFON_LM_HEAD_SCREEN=1; default 0 leaves baseline weights/logits untouched.
struct LmHeadScreen {
    uint8_t* w2bit = nullptr; // chunk-transposed [N/128][K/128][256B scales + 4096B codes]
    int in_features = 0;
    int out_features = 0;
    int bits = 0;
    int topk = 0;
    int n_chunks = 0;

    bool valid() const { return w2bit != nullptr && topk > 0; }
    void release();
};

// Build the 2-bit screen once at model load from the already-loaded EXL3 lm_head.
// Returns an invalid screen (with a stderr warning) if the geometry is unsupported or
// the opt-in VRAM allocation fails, so callers fall back to the exact lm_head path.
LmHeadScreen build_lm_head_screen(const Exl3Linear& lm_head, int topk, cudaStream_t stream);

// Run two-stage screen + exact rescore for M in [1, 8]. Output y_f32 [M, N] contains
// exact EXL3 logits for the candidate 128-col blocks and -1e30f elsewhere, so a full-vocab
// argmax (greedy decode/verify) is bit-exact with the exact lm_head top-1.
// Requires a valid screen and scratch >= ~10 MiB (worst case M=8, N=248320).
void launch_lm_head_screen(
    const half* x,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& lm_head,
    const LmHeadScreen& screen,
    float* y_f32,
    int M,
    cudaStream_t stream
);

} // namespace hf
