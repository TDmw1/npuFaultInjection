source ~/npu-env.sh > /dev/null
cd ~/npuFaultInjection
echo "NPU env ready (mlir-aie $(python3 -m pip show mlir_aie | awk '/^Version/{print $2}'))"
alias npuclean='rm -rf ~/.npu/cache/*'
