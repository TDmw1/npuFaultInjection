#!/bin/bash
# Usage: ./trace_kernel.sh my_design.py
set -e
PY=$1; NAME=${PY%.py}
rm -rf ~/.npu/cache/*                      # kernel edits don't change the cache key
python3 $PY -t 8192                        # JIT build + PASS check, leaves MLIR in cache
mkdir -p build
python3 $PY -t 8192 --xclbin-path build/$NAME.xclbin --insts-path build/${NAME}_insts.bin
python3 test.py --xclbin build/$NAME.xclbin --instr build/${NAME}_insts.bin -k MLIR_AIE \
  -t 8192 --in1-size 16384 --in2-size 4 --out-size 16384
MLIR=$(ls -t ~/.npu/cache/*/input_with_addresses.mlir | head -1)
python3 ~/mlir-aie/python/utils/trace/parse.py --input trace.txt --mlir "$MLIR" --output trace_$NAME.json
python3 ~/mlir-aie/python/utils/trace/get_trace_summary.py --input trace_$NAME.json
