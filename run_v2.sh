#!/usr/bin/env bash
# V2 第一阶段只读取训练源和两份 best.pt，诊断结果另存新目录。
set -euo pipefail
stage="${1:-smoke}"
if (( $# > 0 )); then shift; fi
case "$stage" in
  test|smoke|frozen) ;;
  *) echo "用法  bash run_v2.sh {test|smoke|frozen} [--device cuda] [--batch-size 64]" >&2; exit 2 ;;
esac

# 默认使用脚本所在的 Git 工作区。另建工作区时可用 PFD_ROOT 指向共享数据和权重。
code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="${PFD_ROOT:-$code_dir}"
if [[ "$stage" != test ]]; then
  project="$(cd -- "$project" && pwd)"
fi
cd -- "$code_dir"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

# 标明本次实际运行的分支和提交，便于对照本地推送记录。
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git status --short --branch
  git log -1 --oneline
fi
python - <<'PY'
import sys
import torch
import torchvision
import torchattacks
print("Python", sys.version.split()[0], "torch", torch.__version__,
      "torchvision", torchvision.__version__, "torchattacks", torchattacks.__version__)
print("CUDA", torch.version.cuda, "默认设备",
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PY

if [[ "$stage" != frozen ]]; then
  # 合成测试不依赖真实数据。任何测试失败都中止后续步骤。
  python -m unittest discover -s tests -p 'test_v2.py' -v
  python -m unittest test_conditional_pfd -v
  if [[ "$stage" == test ]]; then exit 0; fi
fi

# smoke 默认取前 128 张，frozen 自动查找相同实验条件下已通过的检查记录。
python diagnose_v2.py --plan configs/thesis_v2.json --phase "$stage" \
  --data-root "$project/data/cifar10_official" \
  --probe-checkpoint "$project/results/official_pgd-clean/best.pt" \
  --teacher-checkpoint "$project/results/official_pgd/best.pt" \
  --output-parent "$project/results/v2" "$@"
