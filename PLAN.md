# Plan: a CUDA engine for the RTX 5060 Ti, forked from 6400LLMaxxing

Goal: beat llama.cpp CUDA (its best settings) on the RTX 5060 Ti at equal quality, on several models, the same way the
RX 6400 engine beat llama.cpp Vulkan. Same rules: 5 runs after a cooldown, median; logits checked against llama.cpp on
every path; results on all test models, not just one.

## What carries over from the RX 6400 engine, and what changes
- Same: GGUF loader, lossless weight repacking into streams, model logic (qwen3, llama, mistral3, qwen35), the speculative
  decoding policy (n-gram + draft model, adaptive, exact sampled acceptance), check / kld / bench modes, server, tools.
- Vulkan push constants -> one `PC` struct passed by value to every kernel (same fields, so the host code ports 1:1).
- Recorded command buffers -> CUDA graphs (stream capture); `steps(n)` = n graph launches.
- Kernels: rewritten in CUDA for 32-wide warps; every launch uses programmatic dependent launch (PDL): a kernel issues
  its weight loads before waiting for the previous kernel (prototype: 341-362 GB/s vs ~313 for llama.cpp's Q4_K matvec).
- Prompt processing: tensor cores (int8 `mma.sync`) instead of dot4 GEMMs.

## Steps
0. Baseline + prototype (done): llama.cpp CUDA numbers, measured 390 GB/s read peak, Q4_K matvec with PDL.
1. (done: 125.4 vs 122.5) Decode, Qwen3-4B Q4_K_M (Q4_K + Q6_K, f16 KV): embed, fused norm+int8 matvec (modes: norm-in, add-out, gate/up SiLU),
   QK-norm + RoPE + KV store, flash-decoding attention, GPU argmax, all in one graph. Gate: `check` vs llama.cpp logits;
   then tg128 vs 122.5 tok/s.
2. (done: int8 KV, depth 4000 105 / 113 vs 100) Decode tuning: launch shapes per matrix, fusion (q/k/v, small ops), int8 KV, long-context attention.
3. (done: pp512 7394 vs 7515, 98%; 99-121% on the other models) Prefill: int8 tensor-core GEMM + prefill attention.
   Target: llama.cpp pp512 7558 (Qwen3-4B).
4. (done: code_edit 1390 vs 694 tok/s, summarize 238 vs 162) Speculative decoding: batched verify pass, n-gram / draft drafts, sampled acceptance.
5. (done: Qwen3.5, Q3_K / Q1_0 / Q2_0; only Qwen3-8B Q3_K decode still behind, -6%) Other formats and architectures: Q3_K, Q1_0, Q2_0, Qwen3.5 hybrid; check on every test model.
6. (done) Server (OpenAI API) + final report (results/RESULTS.md).
7. (done: memory OC worth ~1%, bandwidth capped at ~390 GB/s) Extra (Miles): the finished engine with the memory overclocked to the max in LACT, next to stock numbers.

8. (2026-12-16, Miles: put the engine on gpu1) Bonsai-27B one user (76 vs 65.5 tok/s; Q1_0 kernels), prompt cache
   checkpoints for Qwen3.5 (follow-ups 2.15 s -> 0.1-0.2 s), `--parallel N` (paged KV pool, per-slot DeltaNet state,
   multi pass, scheduler, server port with every RX server feature but images): 4 users 156 vs 127 tok/s.
   Open: long Qwen3.5 prompts behind llama.cpp past ~8k tokens (16k: 1189 vs 1357 tok/s; prompt attention keeps one
   16-row group per block); the gateway entry for gpu1 (website session, Miles's OK); no host-RAM cache of evicted
   slots (llama-server -cram).

9. (2026-12-17, Miles: Gemma port, then MTP) Gemma 4 E2B / E4B (Q4_0 + Q8_0 low-bit kernels, head dims 256 / 512 with the
   sliding window, shared KV layers, per-layer inputs, softcap; fused norm + quantize, gelu dual matvec) and MTP drafting
   (`--mtp`): E2B 348 / 463 / 316 vs llama.cpp + MTP 297 / 403 / 288. Open: Gemma prompt processing (pp2048 15.4k vs 26.1k:
   a tensor-core prompt attention for the head-dim-512 layers), drafting inside multi-slot passes.

10. (2026-12-17, Miles: fix the quirks, add the missing features) Temperature 0 is exact: matvecs without FMA contraction
   (mv_*.cu), exact verify / multi passes (k_mvb with the decode matvec's lane units; Q1_0: the decode matvec over T columns;
   the decode DeltaNet kernels), prompt rows on the same kernels whatever their piece size: greedy answers are bit for bit
   plain decoding whatever the drafting, batching, other users or prompt cache (13 models). Sampled passes keep fast kernels
   (mvf_*.cu, tensor-core Q1_0). Drafts inside shared passes (n-gram / MTP, up to 8 rows): 2 users E2B + MTP +40% greedy,
   +15% sampled; 4 users on par. MTP draft graphs per slot (a slot other than 0 read slot 0's KV). Image input (--mmproj),
   host-RAM prompt cache (--cache-ram). The long-E2B "outlier" (position 463) is llama.cpp's own rounding: vs an F16-weight
   CPU reference, ours mean KL 0.0017 / max 0.15, llama.cpp Q4_0 0.0015 / 0.27.

11. (2026-12-17, Miles: where we fall behind) Prompt speed ahead of llama.cpp on every model at 512 / 2048 / 8192 tokens
   (results/RESULTS.md, "Prompt speed"): Q4_0 GEMM on the Q4_K kernel, tensor-core head-dim-512 prompt attention, int8-KV
   loads overlapped, batched GEMM epilogue loads, warp-per-head RoPE, smaller attention tiles.

## Later (Miles, 2026-12-13)
- (Done 2026-12-17, step 11.) Hybrid prompt processing: find out what llama.cpp's prefill does better (its MMQ kernels: stream-K, tile shapes,
  int8 smem layout, q8_1 quantization; flash attention) and use its techniques (or its kernels, MIT license) for
  prefill while keeping ours for decode. Feasible in principle: prefill is a separate path (`prefill_ub`) that only
  has to leave the same KV cache and hidden state behind. Targets: Qwen3-4B 7365 vs 7515, Qwen3.5-0.8B 23063 vs 23837,
  Llama-3.2-3B 9313 vs 9502, Qwen3-8B Q3_K 3489 vs 3531.
- Site entries (website session's list, 2026-12-13; 1-6 done in both engines' ours-server; 7 done in the RX engine, rx6400-llm dbc8dee: --parallel N, batched decode, paged KV pool; 9 Gemma 4 E2B/E4B + Q4_0 done, 32041c4; 8 image input (Gemma 4, --mmproj, CPU encoder) done, 2a61874; phi3 / Phi-4 mini + Q5_K done, aedc831; /completion done, 0e78072 — all in the RX engine): 7. several requests
  at once (batched decoding, 4 slots + 1 reserved on gpu2); 8. image content (image_url) for vision models; 9. Gemma 4
  E2B/E4B (gemma4: 512/256 head dims, SWA 512, shared KV layers, per-layer embeddings, softcap), Q4_0, phi3 (Phi-4 mini).
  Mostly for the RX 6400 engine (gpu2 lane). Miles will switch on ultracode for these.

## Backlog (Miles, 2026-12-16)
- RX 6400 engine, Gemma 4 speed: prompt E2B 3077 vs llama.cpp 3354 (E4B even), a flash prefill kernel for head dims
  256/512; decode: tune the mvb path (tune_matvec.py does not cover it). Not started.
