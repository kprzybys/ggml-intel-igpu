#!/bin/bash
# Qwen3.5-4B VLM na kp: run.sh NAME cpu|gen9 [extra llama-server args]; env BP = libggml-gen9.so, GEN9_*/KCL_* przechodzą.
# Uruchamiać tylko pod gpu-lock kp.
set -u
NAME=$1; MODE=$2; shift 2
D=~/vlm-gen9; OUT=$D/results; mkdir -p $OUT; M=~/models/vlm/qwen35-4b
BP=${BP:-$HOME/gen9-wt-paddle/ggml-backend/libggml-gen9.so}
ENV=(); [ $MODE = gen9 ] && ENV=(GGML_BACKEND_PATH=$BP GEN9_INFO=${GEN9_INFO:-1})
echo "=== $NAME $MODE $(date +%T) $( [ $MODE = gen9 ] && echo BP=$BP sha=$(sha256sum $BP|cut -c1-12)) env: $(env | grep -E '^(GEN9|KCL)_' | tr '\n' ' ') args: $* ac=$(cat /sys/class/power_supply/A*/online) mhz=$(grep -m1 MHz /proc/cpuinfo|awk '{print $4}')" | tee -a $OUT/runs.log
env "${ENV[@]}" /usr/bin/time -v timeout 3600 python3 $D/llama_vlm.py $M/Qwen3.5-4B-Q4_K_M.gguf $M/mmproj-F16.gguf $OUT/$NAME.json \
  -fa on -ot '^gen9_load_backends_only$=CPU' "$@" > $OUT/$NAME.log 2> $OUT/$NAME.err
rc=$?
echo "=== END $NAME rc=$rc $(date +%T) maxrss_kb=$(grep 'Maximum resident' $OUT/$NAME.err | awk '{print $NF}') pkg_throttle=$(cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count)" | tee -a $OUT/runs.log
python3 -c "
import json
for l in open('$OUT/$NAME.log'):
  d=json.loads(l); d.pop('text'); print(d)"
