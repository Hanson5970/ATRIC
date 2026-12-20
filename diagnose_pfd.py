"""用已有 CIFAR-10 分类器诊断扰动效果。只使用训练集划出的验证子集。"""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torchattacks import FGSM

from robust_cifar10 import build_pfd_sampler, cifar10, load_classifier, make_loader, pgd, split_indices


VARIANTS = ("original", "keep-sign", "fixed", "gaussian")


def match_rms(images, candidates):
    """逐张图像取四组实际 RMS 的最小值。只缩小扰动，避免放大后触发二次裁剪。"""
    delta = torch.stack([candidate - images for candidate in candidates.values()])
    norms = delta.flatten(2).norm(dim=2)
    scales = norms.amin(dim=0, keepdim=True) / norms.clamp_min(1e-12)
    matched = images + delta * scales[:, :, None, None, None]
    return dict(zip(candidates, matched.clamp(0, 1).unbind()))


@torch.no_grad()
def measure(model, images, labels, clean_logits, candidate):
    # 成功次数只统计原先预测正确的图。损失、真实类别概率和扰动强度在全部验证图上平均。
    correct = clean_logits.argmax(1).eq(labels)
    logits = model(candidate)
    flips = correct & logits.argmax(1).ne(labels)
    clean_ce = F.cross_entropy(clean_logits, labels, reduction="none")
    adv_ce = F.cross_entropy(logits, labels, reduction="none")
    delta = (candidate - images).flatten(1) * 255
    return torch.stack([
        correct.sum(), flips.sum(), (adv_ce - clean_ce).sum(),
        (clean_ce.neg().exp() - adv_ce.neg().exp()).sum(),
        delta.abs().amax(1).sum(), delta.square().mean(1).sqrt().sum(),
        delta.ne(0).float().mean(1).sum(),
    ]).double()


def diagnose(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model, state = load_classifier(args.checkpoint, device)
    model.eval().requires_grad_(False)
    cfg = state["settings"]
    args.split_seed, args.val_size = cfg["split_seed"], cfg["val_size"]
    args.eps, args.pgd_alpha = cfg["eps"], cfg["pgd_alpha"]
    data = cifar10(args, train=True)
    _, val = split_indices(data, args.split_seed, args.val_size)
    loader = make_loader(Subset(data, val), args)
    eps = args.eps / 255
    attacks = {"FGSM": FGSM(model, eps=eps), "PGD-20": pgd(model, args, 20)}
    samplers, generators = {}, {}
    for name in VARIANTS:
        args.pfd_variant = name
        samplers[name] = build_pfd_sampler(args, device)
        # 每组独立的同种子随机数流，使 E1 和 E2 复用同一批采样值和置零位置。
        generators[name] = torch.Generator(device=device).manual_seed(args.seed)

    totals = {}
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean = model(images)
        raw = {name: sampler(images, eps, generator=generators[name])
               for name, sampler in samplers.items()}
        matched = match_rms(images, raw)
        # FGSM 和 PGD 仅作原预算参照，不参与四组 RMS 匹配。
        refs = {name: attack(images, labels) for name, attack in attacks.items()}
        for mode, group in (("raw", refs), ("raw", raw), ("matched", matched)):
            for name, candidate in group.items():
                key = mode, name
                totals[key] = totals.get(key, 0) + measure(model, images, labels, clean, candidate)

    n = len(val)
    rows = []
    for (mode, name), total in totals.items():
        correct, flips, ce, drop, linf, rms, nonzero = total.tolist()
        if not correct:
            raise ValueError("验证集没有干净预测正确的图像，无法计算条件攻击成功率")
        rows.append(dict(
            checkpoint=str(args.checkpoint), epoch=state["epoch"], seed=args.seed,
            eps_255=args.eps, mode=mode, method=name, n=n, clean_correct=int(correct),
            flips=int(flips), asr_pct=100 * flips / correct, delta_ce=ce / n,
            true_prob_drop_pp=100 * drop / n, linf_255=linf / n, rms_255=rms / n,
            nonzero_pct=100 * nonzero / n,
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/cifar10_official"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/official_clean/last.pt"))
    parser.add_argument("--distribution", type=Path, default=Path("results/official_fgsm_distribution.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/pfd_diagnosis.csv"))
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # 对应原训练中 64 张图像的半批，批内共享分布扰动参数。
    parser.set_defaults(download=False, workers=0, batch_size=32)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("结果文件已存在，请用 --output 指定新路径")
    rows = diagnose(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"验证集 {rows[0]['n']} 张，干净预测正确 {rows[0]['clean_correct']} 张")
    print("mode     method         ASR    delta_CE   prob_drop(pp)   Linf_255  RMS_255")
    for row in rows:
        print("{mode:8} {method:10} {asr_pct:7.3f}% {delta_ce:11.6f} {true_prob_drop_pp:12.5f}"
              " {linf_255:11.4f} {rms_255:8.4f}".format(**row))
    print(f"已保存至 {args.output}")


if __name__ == "__main__":
    main()
