# 5060Ti-Inferencemaxxing: an LLM inference engine for the NVIDIA RTX 5060 Ti

The CUDA sibling of [6400LLMaxxing](https://github.com/averybaddev/6400LLMaxxing), which beats llama.cpp on an
RX 6400: same model logic (GGUF loader, lossless weight repacking, speculative decoding, logit checks against llama.cpp),
CUDA kernels for the 5060 Ti (Blackwell, sm_120, 8 GB, 36 SMs), CUDA graphs and programmatic dependent launch.
Baseline: llama.cpp CUDA (build b12845, `b80ec40d0`), its best settings. Plan: [`PLAN.md`](PLAN.md).

Status: step 1 (decode, Qwen3-4B Q4_K_M) works: logits match llama.cpp (top-1 100%, mean KL 0.00058 over 72
positions), tg128 124.0 tok/s (llama.cpp 122.5). Numbers: [`results/BASELINE.md`](results/BASELINE.md).

## Build and run
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc && cmake --build build -j6
build/ours check <model.gguf> <ref_logits.bin>     # logits vs llama.cpp (refs from 6400LLMaxxing's dump_logits)
build/ours bench <model.gguf> <n_prompt> <n_gen>    # decode speed
```
Debugging: `OURS_TRACE=1` (no graph, sync after each kernel), `OURS_NO_PDL=1`, `OURS_SKIP=quant,...` (timing only).

## Prototypes
`proto/q4k_mv.cu` (Q4_K matvec with PDL), `proto/bandwidth.cu` (memory read peak).
