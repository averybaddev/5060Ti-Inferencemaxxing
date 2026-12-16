# Results (2026-12-13, several users at once 2026-12-16)

Summary: faster than llama.cpp CUDA in decode on 8 of 9 models (+1% to +31%; Qwen3-8B Q3_K -6%), prompt processing
97-100% on the Q4_K models and ahead on Q6_K / Q1_0 / Q2_0; speculative decoding 2-4x llama.cpp's best mode on code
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
