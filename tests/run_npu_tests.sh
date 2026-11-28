#!/bin/bash
# NPU 算子适配端到端测试脚本
# 用法:
#   bash tests/run_npu_tests.sh              # 运行全部测试
#   bash tests/run_npu_tests.sh --test 1 2 3 # 只运行 TEST 1、2、3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ===== 配置区（根据实际环境修改） =====
MODEL_DIR="../../models"
# ========================================

echo "项目目录: ${PROJECT_ROOT}"
echo ""

cd "${PROJECT_ROOT}"

# 抑制 torch_npu 的 CANN 目录所有者警告和 CANN 的 SyntaxWarning
export PYTHONWARNINGS="ignore::UserWarning:torch_npu.utils.collect_env,ignore::SyntaxWarning"

CMD=(python3 tests/test_npu_operators.py --model_dir "${MODEL_DIR}")

# 透传所有额外参数
if [ $# -gt 0 ]; then
    CMD+=("$@")
fi

exec "${CMD[@]}"
