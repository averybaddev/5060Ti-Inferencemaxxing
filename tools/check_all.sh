#!/bin/bash
# Regression check on every test model: logits vs llama.cpp through decode, prefill and verify passes.
#   tools/check_all.sh [dump_dir]   with a dump dir, our logits of every line go to <dump_dir>/<model>.<mode>.bin, so two
#   runs (before / after a change) can be compared byte for byte: cmp -s or tools/check_all.sh's printout of OURS_DUMP.
cd "$(dirname "$0")/.."
O=${OURS_BIN:-build/ours}; R=~/models/ref; D=$1; [ -n "$D" ] && mkdir -p "$D"
MODES=("" "OURS_KV8=1" "OURS_PREFILL=72" "OURS_VERIFY=2" "OURS_VERIFY=4" "OURS_VERIFY=8" "OURS_KV8=1 OURS_VERIFY=4")
check() {  # model ref [env...]
  local m=$1 r=$2; shift 2
  for mode in "${MODES[@]}"; do
    local tag=$(echo "${mode:-decode}" | tr ' =' '_-')
    printf "%-38s %-26s " "$(basename $m .gguf)" "${mode:-decode}"
    env "$@" $mode ${D:+OURS_DUMP=$D/$(basename $m .gguf).$tag.bin} $O check $m $r 2>/dev/null | tail -1
  done
}
check ~/models/Qwen3-4B-Instruct-2507/Qwen3-4B-Instruct-2507-Q4_K_M.gguf $R/ref_logits_q4km.bin
check /mnt/ssd1tb/models/Qwen3Guard-Gen-4B/Qwen3Guard-Gen-4B.Q4_K_M.gguf $R/ref_Qwen3Guard-Gen-4B.Q4_K_M.bin
check /mnt/ssd1tb/models/Llama-3.2-3B-Instruct/Llama-3.2-3B-Instruct-Q4_K_M.gguf $R/ref_Llama-3.2-3B-Instruct-Q4_K_M.bin
check /mnt/ssd1tb/models/Shieldstral-1.0-3B/Shieldstral-1.0-3B-Q4_K_M.gguf $R/ref_Shieldstral-1.0-3B-Q4_K_M.bin
check /mnt/ssd1tb/models/Bonsai-8B-GGUF/Bonsai-8B-Q1_0.gguf $R/ref_Bonsai-8B-Q1_0.bin
check /mnt/ssd1tb/models/Ternary-Bonsai-8B-Q2_0-upstream/Ternary-Bonsai-8B-Q2_0_g64.gguf $R/ref_Ternary-Bonsai-8B-Q2_0_g64.bin
check /mnt/ssd1tb/models/Qwen3-8B-unsloth/Qwen3-8B-Q3_K_S.gguf $R/ref_Qwen3-8B-Q3_K_S.bin OURS_CTX=2048
check /mnt/ssd1tb/models/Qwen3-0.6B-unsloth/Qwen3-0.6B-Q6_K.gguf $R/ref_Qwen3-0.6B-Q6_K.bin
# Qwen3.5 hybrid (Gated DeltaNet): verify passes keep the state and commit() replays the accepted rows
MODES=("" "OURS_KV8=1" "OURS_PREFILL=72" "OURS_PREFILL=10" "OURS_VERIFY=2" "OURS_VERIFY=4" "OURS_VERIFY=8" "OURS_KV8=1 OURS_VERIFY=4")
check /mnt/ssd1tb/models/Qwen3.5-0.8B-unsloth/Qwen3.5-0.8B-Q4_K_M-requant.gguf $R/ref_Qwen3.5-0.8B-Q4_K_M-requant.bin
check /mnt/ssd1tb/models/Bonsai-27B-GGUF/Bonsai-27B-Q1_0.gguf $R/ref_Bonsai-27B-Q1_0.bin OURS_CTX=2048
