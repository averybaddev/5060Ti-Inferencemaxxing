# Results (2026-12-13)

Summary, RTX 5060 Ti vs llama.cpp CUDA (b12845, best settings), same GGUF files, logits checked against llama.cpp:
- Q4_K / Q6_K models (Qwen3-4B, Qwen3Guard-4B, Llama-3.2-3B, Shieldstral-3B, Qwen3-0.6B): decode -2% to +20%,
  prompt processing 98% to +21%; long context decode +5% (f16 KV) / +12% (int8 KV).
- Speculative decoding (n-gram, draft model, adaptive length up to 31 tokens, exact sampled acceptance):
  code editing 1390 tok/s vs 694, summarizing 238 vs 162, story 130 vs 120 (Qwen3-4B).
- Q3_K / Q1_0 / Q2_0 (Qwen3-8B, Bonsai-8B, Ternary-Bonsai-8B): correct, but 5-7% behind in decode and 17-29% in
  prompt processing (they use the simpler unpacking GEMM).
- Qwen3.5 (hybrid Gated DeltaNet), Qwen3.5-0.8B: decode 515 vs 411 tok/s, pp512 23025 vs 23837, n-gram speculative
  code_edit 1539 vs 636.
- OpenAI-compatible server (`ours-server`, chat prompts rendered with llama.cpp's Jinja templates as llama-server does).
  Not done: dedicated low-bit GEMMs.

RTX 5060 Ti 8 GB, 198 W, stock clocks, CUDA 13.3. llama.cpp CUDA b12845 (`llama-bench -ngl 99 -fa 1`, 3 runs) vs
ours (`build/ours pp <m> 512`, median of 3; `build/ours bench <m> 1 128`). Same GGUF files, greedy, f16 KV.

| Model | pp512 llama.cpp | pp512 ours | tg128 llama.cpp | tg128 ours |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | 7515 | 7394 (98%) | 122.5 | **125.4** (+2%) |
| Qwen3Guard-Gen-4B Q4_K_M | 7530 | 7434 (99%) | 122.5 | **125.4** (+2%) |
| Llama-3.2-3B-Instruct Q4_K_M | 9502 | 9385 (99%) | 160.5 | 156.9 (-2%) |
| Shieldstral-1.0-3B Q4_K_M (mistral3, YaRN) | 9032 | **9095** (+1%) | 146.3 | **149.0** (+2%) |
| Qwen3-0.6B Q6_K | 27927 | **33739** (+21%) | 438.0 | **527.2** (+20%) |

Longer contexts, Qwen3-4B: pp2048 7047 (llama.cpp 7235), pp4000 6358; decode at depth 4000: 105.4 (llama.cpp 100.4),
with int8 KV 113 (llama.cpp q8_0 KV 100.8).

Other formats (`OURS_CTX=2048`):

| Model | pp512 llama.cpp | pp512 ours | tg128 llama.cpp | tg128 ours | mean KL (decode / prefill) |
|---|---|---|---|---|---|
| Qwen3-8B Q3_K_S | 3531 | 2928 (83%) | 95.5 | 88.5 (93%) | 0.0008 / 0.0009 |
| Bonsai-8B Q1_0 | 4891 | 3488 (71%) | 230.4 | 215 (93%) | 0.0001 / 0.0001 |
| Ternary-Bonsai-8B Q2_0 | 4915 | 4047 (82%) | 151.4 | 143 (95%) | 0.0001 / 0.0001 |

Qwen3.5-0.8B Q4_K_M (hybrid: 18 Gated DeltaNet + 6 gated attention layers), mean KL vs llama.cpp 0.0006 (decode),
0.0006 (prefill), 0.0006 (verify passes + state replay), 0.0007 (int8 KV):

| | llama.cpp | ours |
|---|---|---|
| tg128 | 411.4 | 515.3 |
| pp512 / pp2048 | 23837 / - | 23025 / 19258 |
| code_edit plain / best spec | 376 / 636 (ngram-mod) | 510 / 1539 (n-gram) |
| summarize, story (ours n-gram) | | 1042, 560 |

## Quality
`build/ours check` against llama.cpp logits (72 positions; refs from 6400LLMaxxing's dump_logits), decode and with
the first 72 positions through the batched prefill (`OURS_PREFILL=72`):

| Model | top-1 | mean KL (decode / prefill) |
|---|---|---|
| Qwen3-4B Q4_K_M | 100% | 0.00058 / 0.00051 |
| Qwen3Guard-Gen-4B | 98.6% / 97.2% | 0.00087 / 0.00079 |
| Llama-3.2-3B | 100% / 98.6% | 0.00018 / 0.00022 |
| Shieldstral-1.0-3B | 98.6% | 0.0029 / 0.0018 (one near-tie; the RX 6400 engine shows the same position) |
| Qwen3-0.6B Q6_K | 95.5% / 97.0% | 0.0018 / 0.0018 (same as the RX 6400 engine: 0.0020) |

`build/ours pfcmp` (prefill vs decode logits on wikitext, last 64 of n positions): KL <= 0.0006 at n = 500 ... 4000.

## Prefill (Qwen3-4B, pp512, per run, nsys)
| Part | ours | llama.cpp |
|---|---|---|
| fused gate+up Q4_K GEMM (silu*up + int8 quant in the epilogue) | 25.9 ms (71 TOPS) | ~25 ms |
| o / down Q4_K GEMMs (split-K 3) | 15.7 ms | |
| Q6_K GEMMs (down, v) | 10.2 ms (47-50 TOPS) | |
| q, k Q4_K GEMMs | 8.7 ms | |
| row quantizer | 2.8 ms | |
| attention (flash, f16 mma) | 2.4 ms | 4.4 ms |
| total | ~69 ms | ~68 ms |

What mattered: exact int->float conversion (I2F has its own pipe; the FMA pipe is the GEMM's limit), fusing gate+up
with the SiLU and the quantization, deterministic split-K for the 80-tile o/down GEMMs, raw Q6_K units with integer
per-16 scales. Tried and dropped: the Q4_K min term as a bf16 mma (f32 accumulation is quarter rate on GeForce: -5%).

## Speculative decoding (Qwen3-4B Q4_K_M, 256 tokens, greedy, median of 3; `tools/spec_bench.py`)
llama.cpp: a fresh llama-server per run (`ngram-mod` keeps its n-gram table across requests and would replay the
previous identical output). Draft model: Qwen3-0.6B Q6_K. Ours: up to 31 draft tokens, adaptive length.

| prompt | llama.cpp plain | ngram-simple | ngram-mod | draft | ours plain | ngram | draft | ngram+draft |
|---|---|---|---|---|---|---|---|---|
| code_edit | 114.0 | 694.2 | 458.0 | 183.9 | 119.7 | 1380.6 | 259.3 | **1390.2** |
| summarize | 118.0 | 162.3 | 133.3 | 142.9 | 123.7 | **237.6** | 171.8 | 233.9 |
| story | 119.8 | 119.6 | 119.6 | 92.4 | 124.6 | 123.0 | **130.1** | 129.6 |

Verify pass: up to 4 tokens through batched dp4a matvecs (9.4 ms for 2 vs 8.1 for a decode step), more through the
tensor-core prefill path with 32-token tiles (~12 ms for 8 to 32 tokens). Checked with `check OURS_VERIFY=k`.

Sampled (temperature 0.7, top-p 0.9, seed 1), tok/s, ours plain / ngram / draft / ngram+draft: code_edit 117 / 1093 /
241 / 1152, summarize 121 / 223 / 169 / 220, story 115 / 115 / 117 / 116. `build/ours samptest`: the accept/reject
rule reproduces the sampler's distribution (worst deviation 0.0013 over 400k draws).

## Step 7: memory overclock (LACT)
The card was already set in LACT to the maximum memory offset (+6000 MHz: 17001 MHz instead of 14001) with core
offset +400 and locked ranges 2000-3100 (core) / 10000-17001 (memory); every number above was measured there.
`tools/oc_bench.sh`, same runs at stock memory (offset 0, the rest unchanged):

| | memory +6000 (17001 MHz) | stock memory (14001 MHz) |
|---|---|---|
| read bandwidth (`proto/bandwidth.cu`) | 389 GB/s | 387 GB/s |
| ours tg128 / at depth 4000 | 124.9 / 105.6 | 123.8 / 104.4 |
| ours pp512 / pp2048 | 7379 / 7045 | 7340 / 6993 |
| ours Bonsai-8B Q1_0 tg128 | 213.3 | 211.4 |
| ours n-gram spec, code_edit | 1386 | 1332 |
| llama.cpp tg128 / pp512 | 123.5 / 7505 | 122.0 / 7430 |

The memory overclock is worth about 1%: measured bandwidth is 383-390 GB/s at every offset from 0 to +6000 (the
memory clock does change under load: 13801 vs 17001 MHz), and also with the core capped at 2000 MHz (386 GB/s). Reads
stop at ~390 GB/s (87% of the 448 GB/s spec) whatever the clocks. Decode does follow the core clock (115.6 tok/s with the
core capped at 2000 MHz, 120.4 at 2500, 124.9 at 3100): the non-bandwidth part of a token. Raising the core cap to
3487 changes nothing: under this load the card boosts to ~3120 MHz (power / voltage limit). Settings restored after.
