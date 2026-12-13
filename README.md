# 5060Ti-Inferencemaxxing: an LLM inference engine for the NVIDIA RTX 5060 Ti

The CUDA sibling of [6400LLMaxxing](https://github.com/averybaddev/6400LLMaxxing), which beats llama.cpp on an
RX 6400. The plan: fork that engine (model logic, weight formats, speculative decoding, server, quality checks vs
llama.cpp) and give it a CUDA back end for the 5060 Ti (Blackwell, sm_120, 8 GB, 36 SMs, tensor cores).
Baseline: llama.cpp CUDA (build b12845, `b80ec40d0`), its best settings.

Status: kernel prototypes. Numbers: [`results/BASELINE.md`](results/BASELINE.md).

## Prototypes
```
nvcc -O3 -arch=native -std=c++17 proto/q4k_mv.cu -o proto/q4k_mv && proto/q4k_mv     # Q4_K decode matvec
nvcc -O3 -arch=native proto/bandwidth.cu -o proto/bandwidth && proto/bandwidth       # memory read peak
```
