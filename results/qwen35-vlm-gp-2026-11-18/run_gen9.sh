#!/bin/bash
# Krok 1 zlecenia gen9-qwen35: Qwen3.5-4B + mmproj z backendem GEN9 (llama_vlm.py kp-ph-describer, te same 4 zdjęcia/prompt).
# usage: run_gen9.sh NAME [extra llama-server args]; env BP = libggml-gen9.so; GEN9_* przechodzą do serwera.
# Uruchamiać tylko pod gpu-lock gp.
set -u
NAME=$1; shift
BP=${BP:-$HOME/gen9-wt-paddle/ggml-backend/libggml-gen9.so}
V=~/vlm-test; OUT=~/vlm-gen9/results; mkdir -p $OUT
M=$V/models/qwen35-4b-gguf
echo "=== $NAME $(date +%T) BP=$BP sha=$(sha256sum $BP | cut -c1-12) args: $*" | tee -a $OUT/runs.log
GEN9_INFO=${GEN9_INFO:-1} GGML_BACKEND_PATH=$BP /usr/bin/time -v timeout 3600 \
  $V/venv/bin/python $V/scripts/llama_vlm.py $M/Qwen3.5-4B-Q4_K_M.gguf $M/mmproj-F16.gguf $OUT/$NAME.json \
  -fa on -ot '^gen9_load_backends_only$=CPU' "$@" > $OUT/$NAME.log 2> $OUT/$NAME.err
rc=$?
echo "=== END $NAME rc=$rc $(date +%T) maxrss_kb=$(grep 'Maximum resident' $OUT/$NAME.err | awk '{print $NF}')" | tee -a $OUT/runs.log
