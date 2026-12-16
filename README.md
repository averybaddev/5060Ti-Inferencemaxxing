# 5060Ti-Inferencemaxxing: an LLM inference engine for the NVIDIA RTX 5060 Ti

The CUDA sibling of [6400LLMaxxing](https://github.com/averybaddev/6400LLMaxxing), which beats llama.cpp on an
RX 6400: same model logic (GGUF loader, lossless weight repacking, speculative decoding, logit checks against llama.cpp),
CUDA kernels for the 5060 Ti (Blackwell, sm_120, 8 GB, 36 SMs), CUDA graphs and programmatic dependent launch.
Baseline: llama.cpp CUDA (build b12845, `b80ec40d0`), its best settings. Plan: [`PLAN.md`](PLAN.md).

Status: decode faster than llama.cpp CUDA on 8 of 9 test models (Qwen3, Llama 3.2, Mistral 3, Qwen3.5 hybrid DeltaNet;
Q4_K / Q6_K / Q3_K / Q1_0 / Q2_0), prompt processing at 97-100% or ahead, speculative decoding (n-gram + draft model)
2-4x llama.cpp's best on code editing, OpenAI-compatible server serving several users at once (`--parallel N`, paged
KV pool, batched decode; Bonsai-27B 4 users: 156 tok/s vs llama-server 127). Logits checked against llama.cpp on every path.
Numbers: [`results/RESULTS.md`](results/RESULTS.md); baseline: [`results/BASELINE.md`](results/BASELINE.md); plan: [`PLAN.md`](PLAN.md).

## Build and run
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc && cmake --build build -j6
build/ours check <model.gguf> <ref_logits.bin>     # logits vs llama.cpp (refs from 6400LLMaxxing's dump_logits)
build/ours bench <model.gguf> <n_prompt> <n_gen>    # decode speed at depth n_prompt
build/ours pp <model.gguf> <n_prompt>               # prefill speed
build/ours pfcmp <model.gguf> <tokens.bin> <n>      # prefill vs decode logits on the last 64 of n positions (int32 tokens)
build/ours gen <model.gguf> <prompt.tok> <n> [spec] # generation, spec 0 plain / 1 n-gram / 2 draft (OURS_DRAFT_MODEL) / 3 both
build/ours vbench <model.gguf> <ctx> [T]           # verify-pass time per token count
build/ours multitest <model.gguf> [ref.bin]         # several sequences at once vs each alone (OURS_MT_N slots, default 3)
build/ours multibench <model.gguf> <depth> <slots>  # one multi pass (T = 2..slots rows) vs one decode step
build/ours mvsynth <model.gguf> <type> <mode>       # matvec GB/s per K (synthetic); mvbench <model> <layer>: per matrix
tools/check_all.sh [dump_dir]                        # every test model, every path; dumps for byte-exact before/after
```
## Server (OpenAI API)
```
build/ours-server serve <model.gguf> [--host 127.0.0.1] [--port 8090] [--parallel N] [--spec 0-3] [--draft D.gguf]
                  [--alias name] [--reasoning-format deepseek|none]   # OURS_CTX: context per user (default 4096)
```
`GET /health`, `/props`, `/v1/models`, `POST /v1/chat/completions`, `/v1/completions` (text or token ids), llama-server's
native `/completion` (stream or not, `stream_options.include_usage`, `stop`, `max_tokens` / `n_predict`, `temperature` /
`top_p` / `top_k` / `min_p` / `seed` (defaults from the GGUF's `general.sampling.*`), `cache_prompt`, `ignore_eos`;
usage + llama-server-style `timings` incl. `cache_n`), `/tokenize`, `/detokenize`. Chat prompts are tokenized as
llama-server does (one string, special tokens parsed).
`--parallel N` (as llama-server `-np N -kvu`): N generations at once. The KV cache is one pool of `OURS_CTX * N`
positions in 256-position pages; one sequence may use all of it. Plain decode steps of all generating slots run as one
batched pass (each weight read once); prompts are taken in arrival order, in 128-token pieces while others generate.
Speculative decoding (n-gram, plus the draft model with `--draft`, which needs `--parallel 1`) while one generation runs.
Each slot keeps its history as a prompt cache (Qwen3.5: plus a recurrent-state checkpoint 16 tokens before each prompt's
end, so a chat's next turn reuses it); idle slots' pages are taken least recently used first. A full pool ends a request
with llama-server's "Context size has been exceeded." error; a client that leaves stops its prompt processing. Tokenizer and chat template come from libllama
(`LLAMA_DIR`, default `~/llama.cpp-b12845`, vocabulary only), HTTP from its vendored cpp-httplib.
Self-test: `build/ours samptest`.

`OURS_PREFILL=k` makes `check` run the first k positions through the prefill (`OURS_VERIFY=T`: verify passes;
`OURS_DUMP=file`: our logits rows; `OURS_PAGE_SHUFFLE=1`: scattered KV pages). `OURS_KV8=1`: int8 KV cache.
`OURS_CTX`: context size (default 4096).
Debugging: `OURS_TRACE=1` (no graph, sync after each kernel), `OURS_NO_PDL=1`, `OURS_SKIP=quant,...` (timing only),
`OURS_KSPLIT` (split-K parts for o/down, default 3), `OURS_GBN` (prefill GEMM token tile, 128), `OURS_GEMM1` (old GEMM),
`OURS_NO_GLU` (separate gate/up GEMMs + row quantizer instead of the fused gate/up kernel).

## Prototypes
`proto/q4k_mv.cu` (Q4_K matvec with PDL), `proto/bandwidth.cu` (memory read peak).
