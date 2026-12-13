#!/bin/bash
# Step 7: the same measurements at the current LACT clocks (memory bandwidth, ours and llama.cpp on Qwen3-4B, a
# bandwidth-bound low-bit model, speculative decoding). Usage: tools/oc_bench.sh <label>
cd "$(dirname "$0")/.." || exit 1
M=~/models/Qwen3-4B-Instruct-2507/Qwen3-4B-Instruct-2507-Q4_K_M.gguf; B=/mnt/ssd1tb/models/Bonsai-8B-GGUF/Bonsai-8B-Q1_0.gguf
j() { grep -o '"tok_s": [0-9.]*' | head -1 | cut -d' ' -f2; }
echo "== $1  ($(nvidia-smi --query-gpu=clocks.max.mem,clocks.max.sm --format=csv,noheader))"
echo "bandwidth      $(build/bandwidth 2>/dev/null | tail -1)"
echo "ours tg128     $(build/ours bench $M 1 128 2>/dev/null | j)"
echo "ours tg@4000   $(OURS_CTX=4200 build/ours bench $M 4000 128 2>/dev/null | j)"
echo "ours pp512     $(build/ours pp $M 512 2>/dev/null | j)"
echo "ours pp2048    $(build/ours pp $M 2048 2>/dev/null | j)"
echo "ours bonsai tg $(OURS_CTX=2048 build/ours bench $B 1 128 2>/dev/null | j)"
echo "ours spec code_edit $(OURS_CTX=3072 build/ours gen $M tools/prompts/code_edit.tok 256 1 2>/dev/null | j)"
~/llama.cpp-b12845/build-cuda13/bin/llama-bench -m $M -ngl 99 -fa 1 -p 512 -n 128 -r 3 2>/dev/null | grep -E 'pp512|tg128' | awk -F'|' '{print "llama.cpp " $(NF-2) $(NF-1)}'
