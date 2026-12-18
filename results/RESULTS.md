# Results (2026-12-13, several users at once 2026-12-16)

Summary: faster than llama.cpp CUDA in decode on 8 of 9 models (+1% to +31%; Qwen3-8B Q3_K -6%), prompt processing
ahead on every model at 512 / 2048 / 8192 tokens (+3% to +31%, table "Prompt speed" below); speculative decoding 2-4x llama.cpp's best mode on code
editing; OpenAI-compatible server. Details below.

RTX 5060 Ti 8 GB, 198 W, LACT settings as found (see Step 7), CUDA 13.3. llama.cpp CUDA b12845 (`llama-bench -ngl 99
-fa 1`) vs ours (`build/ours pp <m> 512`, median of 3; `build/ours bench <m> 1 128`). Same GGUF files, greedy, f16 KV.
Every model's logits are checked against llama.cpp (decode, prefill and verify passes; table under Quality).

| Model | pp512 llama.cpp | pp512 ours | tg128 llama.cpp | tg128 ours |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | 7515 | 7365 (98%) | 122.5 | **128.7** (+5%) |
| Qwen3Guard-Gen-4B Q4_K_M | 7530 | 7380 (98%) | 122.5 | **129.1** (+5%) |
| Llama-3.2-3B-Instruct Q4_K_M | 9502 | 9313 (98%) | 160.5 | **161.7** (+1%) |
| Shieldstral-1.0-3B Q4_K_M (mistral3, YaRN) | 9032 | 9012 (100%) | 146.3 | **152.9** (+5%) |
| Qwen3-0.6B Q6_K | 27927 | **33716** (+21%) | 438.0 | **547.2** (+25%) |
| Qwen3.5-0.8B Q4_K_M (hybrid DeltaNet) | 23837 | 23063 (97%) | 411.4 | **540.8** (+31%) |
| Qwen3-8B Q3_K_S | 3531 | 3489 (99%) | 95.5 | 90.0 (94%) |
| Bonsai-8B Q1_0 | 4891 | **5803** (+19%) | 230.4 | **236.0** (+2%) |
| Ternary-Bonsai-8B Q2_0 | 4915 | **4993** (+2%) | 151.4 | **152.7** (+1%) |

## Prompt speed, every model ahead (2026-12-17)
`ours pp` (median of 2) vs `llama-bench -ngl 99 -fa 1 -p 512,2048,8192 -n 0 -r 2`, tok/s, f16 KV, same GGUF files:

| Model | llama.cpp pp512 / 2048 / 8192 | ours pp512 / 2048 / 8192 |
|---|---|---|
| Qwen3-4B Q4_K_M | 7495 / 7237 / 5918 | **7805 / 7475 / 6064** |
| Llama-3.2-3B Q4_K_M | 9278 / 9157 / 7560 | **10004 / 9763 / 8293** |
| Shieldstral-1.0-3B Q4_K_M | 8888 / 8859 / 7407 | **9618 / 9313 / 7748** |
| Qwen3-0.6B Q6_K | 27294 / 26987 / 20401 | **35830 / 32540 / 22791** |
| Qwen3.5-0.8B Q4_K_M | 23470 / 24139 / 22915 | **26187 / 26278 / 24805** |
| Qwen3-8B Q3_K_S | 3499 / 3469 / 3103 | **3638 / 3573 / 3224** |
| Bonsai-8B Q1_0 | 4842 / 4762 / 4072 | **6201 / 5950 / 5040** |
| Ternary-Bonsai-8B Q2_0 | 4831 / 4741 / 4095 | **5254 / 5083 / 4427** |
| Gemma 4 E2B Q4_0 | 22456 / 27287 / 24919 | **29342 / 34799 / 32722** (was 17163 / 15368) |
| Gemma 4 E4B Q4_0 | 9604 / 10437 / 9880 | **10848 / 11544 / 11140** (was 4917 / 4526) |
| Bonsai-27B Q1_0, int8 KV, pp16384 | 1357 | **1394** (was 1189) |

What changed (decode speed unchanged, temperature-0 exactness and prompt-split identity kept, checked on 4 models):
- Q4_0 prompt GEMM on the Q4_K kernel (signed nibbles from ldmatrix'd raw bytes). The old k_gemm_lb Q4_0 path picked
  weight words by a per-lane index, which compiles to divergent branches: 44 vs 69 TOPS on E4B's FFN shape.
- Tensor-core prompt attention for Gemma's head-dim-512 layers (they used the decode kernel): two warps per head, each
  with 256 of the dims, partial scores summed through shared memory.
- Prompt attention with int8 KV: the next tile's bytes load into registers during the current tile's math (they were
  loaded and converted synchronously). 32-key tiles for head dim 128 (2 blocks per SM), 16 for Qwen3.5-0.8B.
- GEMM add epilogues load all old values first: one read-modify-write per element made every load wait for the
  previous store (possible aliasing).
- q/k norm + RoPE: one warp per head for prompt pieces (the one-block-per-head kernel stays for <= 8 rows).
- Found on the way: Q4_K Gemma prompts read stale per-32 x sums (the attention merge and norm_add did not write them).

## Exact temperature 0, drafts in shared passes, host-RAM cache, images (2026-12-17)
- Greedy answers are bit for bit plain decoding: `OURS_EXACT=1 OURS_VERIFY=2/7/16/32 ours check` gives logits identical to
  decode on all 13 test models (int8 KV too); `ours multitest` (multi passes) identical on 6; `ours pfsplit` (a prompt cut
  into pieces, or a cached prefix + 1..128 new tokens) identical. Server: 4 concurrent greedy chats give the same text as
  each alone (Gemma E2B + MTP, `--parallel 4`). Decode speed unchanged (Qwen3-4B 125.7 vs 126.5, E2B 191.6 vs 190.4,
  Bonsai-8B 245.6 vs 244.9, Ternary 148.0 vs 147.9 tok/s); multi passes (sampled) as before or faster (Qwen3-4B 4 rows
  10.9 vs 11.5 ms); exact multi passes on Q1_0 run on tensor cores too (k_mvx_q1, 2026-12-18): int8 mma gives the decode's integer
  chunk sums, then the decode's float steps in its order, and the 32-lane butterfly replayed from a stack of partial sums
  (lanes in bit-reversed order; 4 warps per block each an 8-lane subtree): bit-identical to decode (verify 2..32,
  multitest 3 / 6 slots, Bonsai-8B / 27B, int8 KV, scattered pages). Bonsai-27B 4 rows 24.5 ms (sampled 21.7; it was 94).
  Server, 4 greedy users: 147 tok/s total (42 before); greedy drafting works again (gen story 362 tok/s, summarize 127;
  before the exact mode 569 / 142: exact verify passes of more than 8 rows cost ~14 ms per 8 extra rows).
- Drafts in shared passes (E2B + MTP, `--parallel 4`, int8 KV, 300 tokens, tok/s total): 2 users greedy 457 vs 319, 2 users
  sampled 298 vs 262; 4 users 567 vs 562 greedy, 417 vs 421 sampled (the cost model stops drafting there).
- `--cache-ram`: 4 long chats through 2 slots, then the first continues: 1340 of 1357 prompt tokens from host RAM (Qwen3-4B;
  without it 10), Qwen3.5 1304 of 1336 (checkpoint), E2B 1306 of 1322.
- `--mmproj` (E4B, 280 image tokens): same answers as llama-server / the RX engine (NYT front page, season, two-picture
  difference); 3 image + 1 text requests at once 4.6 s.
- Long E2B check (1604 positions) against an F16-weight CPU reference (llama.cpp, the same Q4_0 weights dequantized): ours
  mean KL 0.0017, max 0.15 (position 469); llama.cpp Q4_0 0.0015, max 0.27 (469). The position-463 spike vs llama.cpp was
  llama.cpp's (its KL there 0.046, ours 0.004).

## Gemma 4 E2B / E4B with MTP (2026-12-17)
Google's QAT Q4_0 files, int8 KV, llama.cpp CUDA b12845 (`-fa on -ctk q8_0 -ctv q8_0`). Server chat answers, greedy, one
user, tok/s (code edit / summarize / story); MTP drafter = the model's own `gemma-4-*-it-qat-MTP-Q4_0.gguf`.

| | llama.cpp plain | llama.cpp + MTP (n-max 3, its best) | ours plain | **ours + MTP** (up to 4) |
|---|---|---|---|---|
| E2B, 400 tokens | 160 / 162 / 166 | 297 / 403 / 288 | 164 / 164 / 165 | **348 / 463 / 316** |
| E4B, 300 tokens | (tg128 99) | 265 / 228 / 157 | 103 / 103 / 103 | **300 / 257 / 172** |

- Decode (`bench 512 128` vs `llama-bench tg128`): E2B 190 vs 176, E4B 102 vs 99. Prompt (pp512 / pp2048): E2B 17163 /
  15368 vs 22149 / 26136, E4B 4917 / 4526 vs 9298 / 10097: behind (the 512-wide full-attention layers still use the
  decode attention kernel for prompts; open).
- 4 users at once (`--parallel 4`, 200 tokens each): 563 tok/s total (llama-server `-np 4 -kvu` with MTP: 540, without: 495).
- Quality vs llama.cpp's logits: E2B mean KL 0.0011 (84 positions; 0.0024 over 1604 with the sliding window active), E4B
  0.00055, top-1 96-100%, every path (decode, prefill, verify, int8 KV, scattered pages). `per_layer_model_proj` (F16)
  is stored as Q8_0. MTP: every emitted token is the target's own pick (`tfcheck`: 0 mismatches in every E2B and E4B MTP run, 3300 tokens).

## Several users at once (`--parallel`, 2026-12-16): Bonsai-27B Q1_0 (qwen35 hybrid, 27B), the site's gpu1 model

Server vs llama-server with the site's gpu1 arguments (`-c 65536 -np 4 -kvu -fa on -ctk/-ctv q8_0 -cram 2048`,
ngram-simple drafts); ours `--parallel 4`, `OURS_CTX=16384`, `OURS_KV8=1`. Chat requests, 256 tokens each, all at once.

| | llama-server | ours |
|---|---|---|
| decode tg128 / at depth 4096 (bench) | 65.5 / 62.0 | **76.2 / 73.3** |
| pp512 / pp2048 / pp8192 / pp16384 | 1493 / 1511 / 1458 / 1357 | 1549 / 1514 / 1379 / 1189 |
| 1 user, chat: question / code edit / summarize | 64.4 / 284 / 87 | **75.3 / 573 / 110** (n-gram drafts) |
| 4 users greedy: total (per user) | 127.3 (42.8) | **156.1** (45-48) |
| 4 users sampled (temp 1, top-k 20): total | 127.2 | **145.5** |
| first token, 4 users | 0.68 s | 0.07-0.39 s (prompts in arrival order) |
| chat follow-up turn (2.7k-token history) | 0.32 s | **0.10-0.19 s** (state checkpoint) |
| a 59k-token prompt (one sequence, pool of 65536) | 60 s | 86 s |

Multi pass alone (`ours multibench`, depth 1000): 1 row 13.3 ms, 2 rows 19.8, 3 rows 20.7, 4 rows 21.9 ms (183 tok/s).
Logits: KL vs llama.cpp 0.0001 on every path; multitest (4 slots, scattered pages, real text): multi vs each sequence
alone KL 0.000013, top-1 100%; the same steps interleaved across slots are bit-identical; swapped slots fail.
Single-sequence results are byte-identical to before the change (all 72 check_all lines, also with scattered pages).

Kernels added for it: a tensor-core Q1_0 batched matvec (int8 mma, up to 8 tokens per weight read; 8 tokens 21 ms vs
one decode step 13 ms, was 40), Q1_0 decode matvec 2x faster at K 5120 / 6144 / 17408 (x shared across rows), and the
head-dim-256 gated prompt attention (32-key tiles).

Longer contexts, Qwen3-4B: pp2048 7047 (llama.cpp 7235), pp4000 6358; decode at depth 4000: 105.4 (llama.cpp 100.4),
with int8 KV 113 (llama.cpp q8_0 KV 100.8).

Qwen3.5-0.8B Q4_K_M (hybrid: 18 Gated DeltaNet + 6 gated attention layers), mean KL vs llama.cpp 0.0006 (decode),
0.0006 (prefill), 0.0006 (verify passes + state replay), 0.0007 (int8 KV):

| | llama.cpp | ours |
|---|---|---|
| tg128 | 411.4 | 540.8 |
| pp512 / pp2048 | 23837 / - | 23063 / 19258 |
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
| Qwen3-8B Q3_K_S | 100% | 0.0012 / 0.0008 (one sensitive position; 0.0008 / 0.0009 before the multi-block quantizer) |
| Bonsai-8B Q1_0 | 98.6% | 0.00012 / 0.00010 |
| Ternary-Bonsai-8B Q2_0 | 100% | 0.00013 / 0.00018 |
| Qwen3.5-0.8B | 98.7% | 0.00063 / 0.00063 (verify + state replay: 0.00063) |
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
