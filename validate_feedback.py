"""固定已有 best.pt，在训练集划出的验证集上做跨攻击对照，不训练或重新选模。"""

import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.utils.data import Subset
from torchattacks import MIFGSM

from diagnose_conditional import frozen_model, save_csv
from robust_cifar10 import cifar10, make_loader, pgd, split_indices


@torch.no_grad()
def correct(model, x, y):
    scores = model(x)
    if not torch.isfinite(scores).all():
        raise ValueError("模型输出含非有限值，停止统计")
    return scores.argmax(1).eq(y)


def validate(model, loader, args, eps):
    # 各模型分别生成白盒扰动。固定 PGD 随机流，使不同模型使用相同随机起点。
    torch.manual_seed(args.seed)
    attacks = (pgd(model, args, 20),
               MIFGSM(model, eps=eps, alpha=eps / 10, steps=10, decay=1.0))
    batches = []
    for x, y in loader:
        x, y = x.to(args.device), y.to(args.device)
        clean = correct(model, x, y)
        masks = [clean]
        for attack in attacks:
            adv = attack(x, y)
            if not torch.isfinite(adv).all() or (adv - x).abs().max() > eps + 1e-6:
                raise ValueError("检测到非有限值或超出扰动预算的图像")
            # 与原训练脚本一致，干净图已判错的样本不计入鲁棒正确数。
            masks.append(clean & correct(model, adv, y))
        batches.append(torch.stack(masks, dim=1).cpu())
    clean, pgd_ok, mi_ok = torch.cat(batches).unbind(1)
    # 逐图取交集，两种攻击中任一成功都算失败。
    return dict(clean=clean, pgd20=pgd_ok, mifgsm10=mi_ok, joint=pgd_ok & mi_ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/feedback_train_3407"))
    parser.add_argument("--pgd", type=Path, default=Path("results/official_pgd/best.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/cifar10_official"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=3407, help="验证时 PGD 的随机起点种子")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.set_defaults(workers=0, download=False)
    args = parser.parse_args()
    args.output = args.output or args.run / "cross_validation"
    if args.output.exists() or args.batch_size < 1:
        parser.error("请指定新输出目录和正批量大小")
    paths = {m: args.run / m / "best.pt" for m in
             ("Clean", "B2-Random", "B2-Hard", "Gaussian-Hard")}
    paths["Full-PGD"] = args.pgd
    for path in paths.values():
        if not path.is_file():
            parser.error(f"找不到检查点 {path}")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    data = cifar10(args, train=True)
    report, results = [], {}
    protocol = None
    print("验证集准确率 (%)    epoch   Clean   PGD-20  MI-FGSM-10   两者均正确")
    for name, path in paths.items():
        model, cfg, epoch = frozen_model(path, args.device)
        settings = {k: cfg[k] for k in ("split_seed", "val_size", "eps", "pgd_alpha")}
        if protocol is None:
            protocol = settings
            args.eps, args.pgd_alpha = cfg["eps"], cfg["pgd_alpha"]
            _, val = split_indices(data, cfg["split_seed"], cfg["val_size"])
            loader = make_loader(Subset(data, val), args)
        elif settings != protocol:
            raise ValueError(f"{path} 与对照组的数据划分、预算或 PGD 步长不同")
        masks = validate(model, loader, args, args.eps / 255)
        del model
        results[name] = masks
        pct = {k + "_pct": 100 * v.sum().item() / len(val) for k, v in masks.items()}
        report.append(dict(method=name, checkpoint=str(path), epoch=epoch, n=len(val), **pct))
        print(f"{name:18} {epoch:5d} " + " ".join(f"{v:9.2f}" for v in pct.values()), flush=True)

    pairs = []
    for name, masks in results.items():
        if name == "B2-Hard":
            continue
        for metric, other in masks.items():
            hard = results["B2-Hard"][metric]
            gained, lost = (hard & ~other).sum().item(), (other & ~hard).sum().item()
            gap = 100 * (gained - lost) / len(val)
            pairs.append(dict(control=name, metric=metric, hard_only=gained,
                              control_only=lost, hard_minus_control_pp=gap))
            if metric == "joint":
                print(f"B2-Hard 减 {name} 联合准确率 {gap:+.2f} pp，独有正确 {gained} 对 {lost} 张")
    args.output.mkdir(exist_ok=False, parents=True)
    save_csv(args.output / "summary.csv", report)
    save_csv(args.output / "paired.csv", pairs)
    config = dict(vars(args), split_seed=protocol["split_seed"], val_size=len(val),
                  pgd_steps=20, mi_steps=10, mi_alpha_255=args.eps / 10, mi_decay=1.)
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    print(f"结果已保存至 {args.output}")


if __name__ == "__main__":
    main()
