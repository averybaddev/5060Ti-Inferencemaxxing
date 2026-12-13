# Baseline and first kernel (2026-12-13)

RTX 5060 Ti 8 GB, 198 W power limit, stock clocks, CUDA 13.3. Measured memory read peak: **390 GB/s** (spec 448;
`proto/bandwidth.cu`).

## llama.cpp CUDA (b12845), llama-bench, -fa 1, 5 runs
| Model | size | tg128 tok/s | pp512 tok/s | share of 390 GB/s in tg (whole file per token) |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | 2.49 GB | 122.5 | 7558 | ~78% |
| Qwen3-8B Q3_K_S | 3.76 GB | 95.5 | 3531 | ~85-92% (untied embeddings: less than the file is read) |
| Ternary-Bonsai-8B Q2_0 | 2.30 GB | 151.4 | 4915 | ~89% |
| Bonsai-8B Q1_0 | 1.15 GB | 230.4 | 4891 | ~68% |
| Qwen3.5-0.8B Q4_K_M | 0.52 GB | 411.4 | 23837 | ~55% |

Speculative decoding, Qwen3.5-0.8B, code_edit prompt (`code_edit.qwen35.tok` from 6400LLMaxxing), 256 tokens, greedy,
fresh llama-server per run, 5 runs: plain 376.0, `ngram-simple` 608.8, `ngram-mod` **635.7** tok/s.
(RX 6400 for scale: our engine 183 / 409, llama.cpp Vulkan 123 / 217.)

Inside a Qwen3-4B decode (nsys, tg64): llama.cpp's matvec kernels take 7.7 ms of ~8.2 ms per token;
Q4_K at ~313 GB/s (80%), Q6_K at ~355 GB/s (91%); the rest is q8_1 quantization (0.48 ms), attention (0.44 ms), norms.

## First Q4_K decode kernel (`proto/q4k_mv.cu`)
GGUF layout unchanged, int8 activations + dp4a, all 16-byte weight loads issued before any math, R rows per warp.
Weights rotate over >1 GB of copies (no L2 hits). Error vs a float reference < 4e-4 (relative to sum |w x|).

| Qwen3-4B shape | plain launches | with PDL |
|---|---|---|
| q 4096x2560 | 288 GB/s | **354** |
| k 1024x2560 | 180 | **350** |
| q+k+v fused 6144x2560 | 311 | **355** |
| gate+up fused 19456x2560 | 348 | **362** |
| o 2560x4096 | 288 | **341** |
| down 2560x9728 | 304 | **324** |

Without PDL, every launch pays ~4 us to fill and drain the GPU (from the size sweep: the kernel streams at ~363 GB/s
plus a fixed ~4 us). Programmatic dependent launch lets the next kernel start and load its weights (which do not
depend on the previous kernel) while the previous one finishes; it waits (`cudaGridDependencySynchronize`) only
before reading the activations. Launch shape (rows per warp, warps per block) changes little.
Note: `test-backend-ops perf` reuses one matrix that fits in the 32 MB L2, so its GB/s are not comparable.

Expected gain for Qwen3-4B decode: matvecs at ~355 GB/s instead of ~325 plus fused small ops: roughly +10-15% (~135 tok/s).
