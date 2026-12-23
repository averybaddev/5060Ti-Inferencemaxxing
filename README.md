# 5060Ti-Inferencemaxxing: an LLM inference engine for the NVIDIA RTX 5060 Ti

The CUDA sibling of [6400LLMaxxing](https://github.com/averybaddev/6400LLMaxxing), which beats llama.cpp on an
RX 6400: same model logic (GGUF loader, lossless weight repacking, speculative decoding, logit checks against llama.cpp),
CUDA kernels for the 5060 Ti (Blackwell, sm_120, 8 GB, 36 SMs), CUDA graphs and programmatic dependent launch.
Baseline: llama.cpp CUDA (build b12845, `b80ec40d0`), its best settings. Plan: [`PLAN.md`](PLAN.md).

Status: decode faster than llama.cpp CUDA on 8 of 9 test models (Qwen3, Llama 3.2, Mistral 3, Qwen3.5 hybrid DeltaNet;
Q4_K / Q6_K / Q3_K / Q1_0 / Q2_0), prompt processing ahead on every model (+3% to +31% at 512 / 2048 / 8192 tokens; Gemma 4 E2B / E4B included), speculative decoding (n-gram + draft model)
2-4x llama.cpp's best on code editing, OpenAI-compatible server serving several users at once (`--parallel N`, paged
KV pool, batched decode; Bonsai-27B 4 users: 156 tok/s vs llama-server 127). Logits checked against llama.cpp on every path.
Numbers: [`results/RESULTS.md`](results/RESULTS.md); baseline: [`results/BASELINE.md`](results/BASELINE.md); plan: [`PLAN.md`](PLAN.md).

## Requirements
- An NVIDIA RTX 5060 Ti (Blackwell, `sm_120`). Other GPUs are not supported: the kernels and launch shapes are tuned
  for this card (`CMAKE_CUDA_ARCHITECTURES 120`).
- Linux, CUDA toolkit 13 (tested: 13.3, driver 580), CMake 3.24+, a C++17 compiler.
- For the server only: a llama.cpp checkout built with CUDA, used for its tokenizer, chat templates and HTTP library
  (tested: build b12845, `b80ec40d0`). The engine itself does not use llama.cpp.
- Models: GGUF files of the architectures `qwen3`, `llama`, `mistral3`, `qwen35` (Qwen3.5 hybrid, e.g. Bonsai-27B) with
  Q4_K / Q6_K / Q3_K / Q1_0 / Q2_0 weights (e.g. Qwen3-4B-Instruct-2507 Q4_K_M, Llama-3.2-3B-Instruct Q4_K_M,
  Bonsai-8B / Bonsai-27B Q1_0, Ternary-Bonsai-8B Q2_0), and `gemma4` E2B / E4B (Google's QAT Q4_0 files; no MoE 26B), with
  their MTP drafters (`--mtp`). Anything else stops with "unsupported ...".

## Quick start
```
# 1. llama.cpp (only needed for the server)
git clone --depth 1 --branch b12845 https://github.com/ggml-org/llama.cpp ~/llama.cpp-b12845 && cd ~/llama.cpp-b12845
cmake -S . -B build-cuda13 -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build-cuda13 -j6 --target llama-server
# 2. this engine
cd ~/5060Ti-Inferencemaxxing
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc && cmake --build build -j6
# (another llama.cpp location: add -DLLAMA_DIR=/path; the libraries must be in its build-cuda13/bin)
# 3. serve a model (OpenAI-compatible API on port 8090)
OURS_CTX=8192 build/ours-server serve ~/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --port 8090
curl -s localhost:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":100}'
```
Without a built llama.cpp, CMake says so and builds only `build/ours` (benchmarks and checks, no server).

## Command-line tools
`gen`, `bench` and the checks take prompts as token ids: a text file of numbers separated by spaces (`.tok`, examples in
`tools/prompts/`). Make one with the server running: 
`curl -s localhost:8090/tokenize -d '{"content":"your text"}' | python3 -c 'import json,sys; print(*json.load(sys.stdin)["tokens"])' > p.tok`
```
build/ours gen <model.gguf> <prompt.tok> <n> [spec] # generation, spec 0 plain / 1 n-gram / 2 draft (OURS_DRAFT_MODEL) / 3 both
build/ours bench <model.gguf> <n_prompt> <n_gen>    # decode speed at depth n_prompt
build/ours pp <model.gguf> <n_prompt>               # prefill speed
build/ours check <model.gguf> <ref_logits.bin>     # logits vs llama.cpp (refs from 6400LLMaxxing's dump_logits)
build/ours pfcmp <model.gguf> <tokens.bin> <n>      # prefill vs decode logits on the last 64 of n positions (int32 tokens)
build/ours vbench <model.gguf> <ctx> [T]           # verify-pass time per token count
build/ours multitest <model.gguf> [ref.bin]         # several sequences at once vs each alone (OURS_MT_N slots, default 3)
build/ours multibench <model.gguf> <depth> <slots>  # one multi pass (T = 2..slots rows) vs one decode step
build/ours mvsynth <model.gguf> <type> <mode>       # matvec GB/s per K (synthetic); mvbench <model> <layer>: per matrix
build/ours samptest                                  # self-test of the speculative sampling rule
tools/check_all.sh [dump_dir]                        # every test model, every path; dumps for byte-exact before/after
```
## Server (OpenAI API)
```
build/ours-server serve <model.gguf> [--host 127.0.0.1] [--port 8090] [--parallel N] [--spec 0-3] [--draft D.gguf] [--mtp M.gguf]
                  [--cache-ram MiB] [--mmproj vision.gguf] [--alias name] [--reasoning-format deepseek|none]
                  # OURS_CTX: context per user (default 4096)
```
`GET /health`, `/props`, `/v1/models`, `POST /v1/chat/completions`, `/v1/completions` (text or token ids), llama-server's
native `/completion` (stream or not, `stream_options.include_usage`, `stop`, `max_tokens` / `n_predict`, `temperature` /
`top_p` / `top_k` / `min_p` / `seed` (defaults from the GGUF's `general.sampling.*`), `cache_prompt`, `ignore_eos`, `response_format` (`json_object` / `json_schema`), `json_schema` and `grammar` (chat: llama.cpp's grammar for the answer, the thinking block left free; such a request runs without drafts; an unusable schema: 400; `/props` lists `response_format`);
usage + llama-server-style `timings` incl. `cache_n`), `/tokenize`, `/detokenize`. Chat prompts are tokenized as
llama-server does (one string, special tokens parsed).
`--parallel N` (as llama-server `-np N -kvu`): N generations at once. The KV cache is one pool of `OURS_CTX * N`
positions in 256-position pages; one sequence may use all of it. Plain decode steps of all generating slots run as one
batched pass (each weight read once); prompts are taken in arrival order, in 128-token pieces while others generate.
Speculative decoding: n-gram, plus the draft model with `--draft` (needs `--parallel 1`). While one generation runs, its
drafts get verify passes of their own; while several run, up to 4 n-gram / MTP draft tokens per slot ride along in the
shared batched pass (not Qwen3.5, whose DeltaNet rows run one token per slot).
`--mtp <drafter.gguf>` (Gemma 4): the model's MTP drafter (`gemma4-assistant` GGUF, e.g. `gemma-4-E2B-it-qat-MTP-Q4_0.gguf`)
drafts up to 4 tokens per step (`OURS_MTP_N`) from the target's own KV cache and hidden state.
Temperature 0 is exact: draft checks and shared passes run every row through the decode step's own math (the matvecs
are built without FMA contraction), so a greedy answer is bit for bit the plain decode answer, whatever the drafting,
timing or other users (`ours tfcheck <model> <prompt.tok> <gen.tok>`: every generated token is the plain decode pick;
`OURS_EXACT=1 OURS_VERIFY=T ours check ...`: verify rows identical to decode). Sampled requests keep the faster batched
kernels for their own draft checks.
`--mmproj <vision.gguf>` (Gemma 4): image input (`image_url` content parts, base64 `data:` URLs), encoded on the CPU by
llama.cpp's mtmd (`--mmproj-threads 6`, `--image-min-tokens` / `--image-max-tokens`); the image rows enter the model as
input embeddings; encoded images are cached (16), and a follow-up turn reuses the prompt cache through them.
`--cache-ram MiB` (default 8192, `-1` no limit, `0` off; llama-server's `-cram`): a sequence whose slot goes to another
prompt, or whose pages are taken, is kept in host RAM (KV pages, Qwen3.5 recurrent state and checkpoint); a later prompt
that continues it more than its slot's own cache does gets it back instead of a prefill.
Each slot keeps its history as a prompt cache (Qwen3.5: plus a recurrent-state checkpoint 16 tokens before each prompt's
end, so a chat's next turn reuses it); idle slots' pages are taken least recently used first. A full pool ends a request
with llama-server's "Context size has been exceeded." error; a client that leaves stops its prompt processing. Tokenizer and chat template come from libllama
(`LLAMA_DIR`, default `~/llama.cpp-b12845`, vocabulary only), HTTP from its vendored cpp-httplib.
## Settings (environment variables)
- `OURS_CTX`: context per user in tokens (default 4096; with `--parallel N` the pool holds `OURS_CTX * N`).
- `OURS_KV8=1`: int8 KV cache (half the memory).
- `OURS_DRAFT_MODEL`: draft model for `gen` spec 2 / 3. `OURS_TEMP`, `OURS_TOP_P`, `OURS_TOP_K`, `OURS_MIN_P`,
  `OURS_SEED`: sampling for `gen` (default greedy).

Testing and debugging only: `OURS_PREFILL=k` makes `check` run the first k positions through the prefill (`OURS_VERIFY=T`: verify passes;
`OURS_DUMP=file`: our logits rows; `OURS_EXACT=1`: verify passes in the exact form; `OURS_PAGE_SHUFFLE=1`: scattered KV pages),
`ours pfsplit <model> <n> <piece>` (a prompt in pieces gives the same last logits), `OURS_MT_FAST=1` (multitest / multibench: the
sampled form), `OURS_NOSHARED=1` (no drafts in shared passes), `OURS_SCHEDDBG=1` (prints each shared pass), `OURS_TRACE=1` (no graph, sync after each kernel), `OURS_NO_PDL=1`, `OURS_SKIP=quant,...` (timing only),
`OURS_KSPLIT` (split-K parts for o/down, default 3), `OURS_GBN` (prefill GEMM token tile, 128), `OURS_GEMM1` (old GEMM),
`OURS_NO_GLU` (separate gate/up GEMMs + row quantizer instead of the fused gate/up kernel), `OURS_NOCK=1` (no Qwen3.5
prompt-cache checkpoints), `OURS_VMVH` (largest Qwen3.5 piece run as matvecs, 16), `OURS_MVB1=1` (older Q1_0 batched
matvec), `OURS_MVX0=1` (exact Q1_0 passes: the decode matvec once per column), `OURS_PF_DECATT=1` (decode attention for prompts), `OURS_PF_DECATT_F=1` (Gemma head-dim-512 layers only), `OURS_Q40LB=1` (old Q4_0 prompt GEMM), `OURS_DEBUG_PROMPT=1` (server prints prompt token ids), `OURS_DEBUG_GRAMMAR=1` (server prints each response_format grammar).

## Prototypes
`proto/q4k_mv.cu` (Q4_K matvec with PDL), `proto/bandwidth.cu` (memory read peak).

## License
MIT, see [`LICENSE`](LICENSE). Use it freely; keep the copyright notice.
