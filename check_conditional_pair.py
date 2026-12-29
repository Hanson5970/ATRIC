"""复核 B2 和 B2-fixed 的首轮训练。只读历史记录，新权重另存。"""

import argparse
import csv
import json
import os
import random
from datetime import datetime
from pathlib import Path

# 在导入 torch、初始化 CUDA 之前设置，避免影响其他训练进程。
if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

import train_conditional as training


METHODS = ("B2", "B2-fixed")


def first_row(folder, method):
    with (folder / method / "metrics.csv").open(encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
    if int(row["epoch"]) != 1:
        raise ValueError(f"{folder}/{method} 缺少首轮记录")
    row.pop("train_seconds", None)
    return row


def differences(a, b, ignore=()):
    return {k: [a.get(k), b.get(k)] for k in sorted((a.keys() | b.keys()) - set(ignore))
            if k not in a or k not in b or a[k] != b[k]}


def compare_models(output):
    # 逐项比较全部参数和缓冲区，包括 BatchNorm 的运行统计量。
    a, b = [torch.load(output / m / "last.pt", map_location="cpu", weights_only=True)["model"]
            for m in METHODS]
    return sorted(k for k in a.keys() | b.keys()
                  if k not in a or k not in b or a[k].dtype != b[k].dtype
                  or not torch.equal(a[k], b[k]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output", type=Path, help="指定尚不存在的复核目录")
    opts = parser.parse_args()
    old = [Path(f"results/conditional_{kind}_{opts.seed}") for kind in ("train", "fixed")]
    configs = [json.loads((d / "config.json").read_text(encoding="utf-8")) for d in old]
    changed = differences(*configs, ignore=("output", "methods", "prepare_seconds"))
    rows = [first_row(d, m) for d, m in zip(old, METHODS)]
    history = differences(*rows)
    print("历史配置差异字段", list(changed), flush=True)
    print("历史首轮差异（B2、B2-fixed）", history, flush=True)
    if changed:
        raise SystemExit("历史配置不一致，请先检查上述字段。本次未启动训练。")

    # 沿用原训练配置，尤其是划分、批大小、参考库索引与扰动预算。
    cfg = configs[0].copy()
    expected = cfg.pop("reference_indices")
    cfg.pop("prepare_seconds", None)
    if cfg["seed"] != opts.seed:
        raise SystemExit("历史训练种子与目录不一致。")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = opts.output or Path(f"results/pair_check_{opts.seed}_{stamp}")
    if folder.exists():
        raise SystemExit(f"复核目录已存在，请使用新目录 {folder}")
    cfg.update(output=folder, methods=list(METHODS), epochs=1,
               data_root=Path(cfg["data_root"]), reference=Path(cfg["reference"]))
    args = argparse.Namespace(**cfg)
    torch.backends.cudnn.benchmark = False
    # 遇到不支持确定性执行的算子直接报错，避免悄悄放宽复核条件。
    torch.use_deterministic_algorithms(True)
    teacher, settings, epoch = training.frozen_model(args.reference, args.device)
    if epoch != args.reference_epoch or any(settings[k] != cfg[k] for k in
                                            ("split_seed", "val_size", "eps", "pgd_alpha")):
        raise SystemExit("当前教师轮次、数据划分或扰动预算与历史记录不符。")
    data = training.cifar10(args, train=True)
    print("正在构建两组共享的参考库", flush=True)
    train, val, bank = training.prepare(args, data, teacher)
    del teacher
    if bank[1].tolist() != expected:
        raise SystemExit("当前参考索引与历史记录不符，未启动学生训练。")

    folder.mkdir(parents=True, exist_ok=False)
    print("复核输出目录", folder, flush=True)
    audit = dict(cfg, reference_indices=expected, torch_version=str(torch.__version__),
                 cuda_version=torch.version.cuda, deterministic=True)
    (folder / "config.json").write_text(json.dumps(audit, default=str, indent=2), encoding="utf-8")
    for method in METHODS:
        random.seed(args.seed)
        np.random.seed(args.seed)
        # train_one 会重置 torch、数据顺序、分组及采样的随机数流。
        training.train_one(args, method, data, train, val, bank)

    new = differences(*(first_row(folder, m) for m in METHODS))
    tensors = compare_models(folder)
    report = dict(history_differences=history, metric_differences=new, tensor_differences=tensors,
                  passed=not new and not tensors)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("复核首轮指标差异", new)
    print("状态张量差异数", len(tensors))
    if not report["passed"]:
        raise SystemExit("复核未通过，请查看 report.json，暂缓扩大实验。")
    print("首轮配对复核通过。此结果仅适用于本次执行条件。")


if __name__ == "__main__":
    main()
