# 5060Ti-Inferencemaxxing: an LLM inference engine for the NVIDIA RTX 5060 Ti

The CUDA sibling of [6400LLMaxxing](https://github.com/averybaddev/6400LLMaxxing), which beats llama.cpp on an
RX 6400: same model logic (GGUF loader, lossless weight repacking, speculative decoding, logit checks against llama.cpp),
CUDA kernels for the 5060 Ti (Blackwell, sm_120, 8 GB, 36 SMs), CUDA graphs and programmatic dependent launch.
Baseline: llama.cpp CUDA (build b12845, `b80ec40d0`), its best settings. Plan: [`PLAN.md`](PLAN.md).

Status (Qwen3-4B Q4_K_M): decode and batched prefill work; logits match llama.cpp (top-1 100%, mean KL ~0.0006 over
72 positions). Decode tg128 125.4 tok/s (llama.cpp 122.5), at depth 4000 105.4 (llama.cpp 100.4). Prefill pp512 7394,
pp2048 7047 (llama.cpp 7515 / 7235: still behind). Also checked on Qwen3Guard-4B, Llama-3.2-3B,
Shieldstral-3B (mistral3), Qwen3-0.6B, Qwen3.5-0.8B (hybrid DeltaNet), Qwen3-8B Q3_K, Bonsai Q1_0 / Q2_0: [`results/RESULTS.md`](results/RESULTS.md); baseline: [`results/BASELINE.md`](results/BASELINE.md).

## Build and run
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc && cmake --build build -j6
build/ours check <model.gguf> <ref_logits.bin>     # logits vs llama.cpp (refs from 6400LLMaxxing's dump_logits)
build/ours bench <model.gguf> <n_prompt> <n_gen>    # decode speed at depth n_prompt
build/ours pp <model.gguf> <n_prompt>               # prefill speed
build/ours pfcmp <model.gguf> <tokens.bin> <n>      # prefill vs decode logits on the last 64 of n positions (int32 tokens)
build/ours gen <model.gguf> <prompt.tok> <n> [spec] # generation, spec 0 plain / 1 n-gram / 2 draft (OURS_DRAFT_MODEL) / 3 both
build/ours vbench <model.gguf> <ctx> [T]           # verify-pass time per token count
```
## Server (OpenAI API)
```
build/ours-server serve <model.gguf> [--host 127.0.0.1] [--port 8090] [--spec 0-3] [--draft D.gguf] [--alias name]
                  [--reasoning-format deepseek|none]          # context: OURS_CTX (default 4096)
```
`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` (stream or not, `stream_options.
include_usage`, `stop`, `max_tokens`, `temperature` / `top_p` / `top_k` / `seed`; usage + llama-server-style `timings`).
Speculative decoding by default (n-gram, plus the draft model with `--draft`); one generation at a time; a request that
shares a prefix with the previous one reuses its KV cache. Tokenizer and chat template come from libllama
(`LLAMA_DIR`, default `~/llama.cpp-b12845`, vocabulary only), HTTP from its vendored cpp-httplib.
Self-tests: `build/ours samptest`, `build/ours-server thinktest`.

`OURS_PREFILL=k` makes `check` run the first k positions through the prefill. `OURS_KV8=1`: int8 KV cache.
`OURS_CTX`: context size (default 4096).
Debugging: `OURS_TRACE=1` (no graph, sync after each kernel), `OURS_NO_PDL=1`, `OURS_SKIP=quant,...` (timing only),
`OURS_KSPLIT` (split-K parts for o/down, default 3), `OURS_GBN` (prefill GEMM token tile, 128), `OURS_GEMM1` (old GEMM),
`OURS_NO_GLU` (separate gate/up GEMMs + row quantizer instead of the fused gate/up kernel).

## Prototypes
`proto/q4k_mv.cu` (Q4_K matvec with PDL), `proto/bandwidth.cu` (memory read peak).
