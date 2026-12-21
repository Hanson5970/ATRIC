"""D1–D5 验证集实验。交换真实 FGSM 扰动，检验扰动与图像及类别的对应关系。"""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.utils.data import Subset
from torchattacks import FGSM

from diagnose_pfd import match_rms, measure
from robust_cifar10 import build_pfd_sampler, cifar10, load_classifier, make_loader, split_indices


def shuffled_indices(labels, generator, *, same_class):
    """在整个验证集上生成无自配对的一一映射，全局组允许偶然同类。"""
    indices = torch.arange(len(labels))
    groups = [indices[labels == c] for c in labels.unique()] if same_class else [indices]
    source = torch.empty_like(indices)
    for group in groups:
        if len(group) < 2:
            raise ValueError("同类交换要求验证集每个出现的类别至少有两张图像")
        # 拒绝有固定点的置换。每个原始扰动刚好使用一次。
        while True:
            perm = group[torch.randperm(len(group), generator=generator)]
            if not (perm == group).any():
                source[group] = perm
                break
    return source


def cache_validation(model, loader, eps, device):
    # 每个模型只生成一次 FGSM。CPU 缓存允许跨批次打乱，并保留原始验证集顺序。
    attack = FGSM(model, eps=eps)
    batches = []
    for images, labels in loader:
        x = images.to(device)
        with torch.no_grad():
            logits = model(x)
        adv = attack(x, labels.to(device))
        batches.append((images, labels, logits.cpu(), adv.detach().cpu()))
    return tuple(torch.cat(parts) for parts in zip(*batches))


@torch.no_grad()
def run_seed(args, model, cache, samplers, seed, device):
    images, labels, logits, fgsm = cache
    n = len(labels)
    generator = torch.Generator().manual_seed(seed)
    same = shuffled_indices(labels, generator, same_class=True)
    mixed = shuffled_indices(labels, generator, same_class=False)
    overlap = labels[mixed].eq(labels).float().mean().item() * 100
    noise = {key: torch.Generator(device=device).manual_seed(seed) for key in samplers}
    totals = {}
    for start in range(0, n, args.batch_size):
        sl = slice(start, start + args.batch_size)
        x, y, clean = images[sl].to(device), labels[sl].to(device), logits[sl].to(device)
        raw = {"D1-own": fgsm[sl].to(device)}
        # 交换带符号的像素差值，叠加到接收图后重新裁剪，避免交换整张图像。
        for name, source in (("D2-class", same), ("D3-global", mixed)):
            idx = source[sl]
            delta = fgsm[idx] - images[idx]
            raw[name] = (x + delta.to(device)).clamp(0, 1)
        for name, sampler in samplers.items():
            raw[name] = sampler(x, args.eps / 255, generator=noise[name])

        # 五组共同匹配，每张图的目标 RMS 为五种实际扰动中的最小值。
        for mode, group in (("raw", raw), ("matched", match_rms(x, raw))):
            for name, candidate in group.items():
                key = mode, name
                totals[key] = totals.get(key, 0) + measure(model, x, y, clean, candidate)

    rows = []
    for (mode, name), total in totals.items():
        correct, flips, ce, drop, linf, rms, nonzero = total.tolist()
        if not correct:
            raise ValueError("没有干净预测正确的图像，无法计算 ASR")
        rows.append(dict(seed=seed, mode=mode, method=name, n=n, clean_correct=int(correct),
                         flips=int(flips), asr_pct=100 * flips / correct, delta_ce=ce / n,
                         true_prob_drop_pp=100 * drop / n, linf_255=linf / n, rms_255=rms / n,
                         nonzero_pct=100 * nonzero / n, d3_same_class_pct=overlap))
    return rows


def summarize(rows):
    print("mode     method          ASR(%) mean±sd     delta_CE   RMS_255   Linf_255")
    for mode in ("raw", "matched"):
        scores = {}
        for method in sorted({r["method"] for r in rows}):
            group = [r for r in rows if r["mode"] == mode and r["method"] == method]
            values = [r["asr_pct"] for r in group]
            scores[method] = values
            print(f"{mode:8} {method:13} {mean(values):7.3f}±{stdev(values):6.3f}"
                  f" {mean(r['delta_ce'] for r in group):12.6f}"
                  f" {mean(r['rms_255'] for r in group):9.4f}"
                  f" {mean(r['linf_255'] for r in group):10.4f}")
        # 在同一随机种子内先求差，再汇总。波动只反映交换与采样的随机性。
        gaps = [a - b for a, b in zip(scores["D2-class"], scores["D3-global"])]
        print(f"{mode} 同类减全局 ASR 差值 {mean(gaps):+.3f} ± {stdev(gaps):.3f} 个百分点")


def diagnose(args, checkpoint):
    device = torch.device(args.device)
    model, state = load_classifier(checkpoint, device)
    model.eval().requires_grad_(False)
    cfg = state["settings"]
    args.split_seed, args.val_size, args.eps = cfg["split_seed"], cfg["val_size"], cfg["eps"]
    samplers = {}
    for name, variant in (("D4-original", "original"), ("D5-gaussian", "gaussian")):
        args.pfd_variant = variant
        samplers[name] = build_pfd_sampler(args, device)
    data = cifar10(args, train=True)
    _, val = split_indices(data, args.split_seed, args.val_size)
    print(f"模型 {checkpoint}，第 {state['epoch']} 轮，验证集 {len(val)} 张", flush=True)
    cache = cache_validation(model, make_loader(Subset(data, val), args), args.eps / 255, device)
    rows = []
    for seed in range(args.seed, args.seed + args.repeats):
        result = run_seed(args, model, cache, samplers, seed, device)
        rows.extend(dict(checkpoint=str(checkpoint), epoch=state["epoch"], split_seed=args.split_seed,
                         eps_255=args.eps, distribution=str(args.distribution), **row) for row in result)
        print(f"种子 {seed} 完成，全局交换中同类占比 {result[0]['d3_same_class_pct']:.2f}%", flush=True)
    print(f"干净预测正确 {rows[0]['clean_correct']} 张")
    summarize(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/cifar10_official"))
    parser.add_argument("--checkpoints", type=Path, nargs="+", default=[
        Path("results/official_clean/last.pt"), Path("results/official_pgd/best.pt")])
    parser.add_argument("--distribution", type=Path, default=Path("results/official_fgsm_distribution.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/fgsm_shuffle.csv"))
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--repeats", type=int, default=5, help="连续随机种子数，至少为 2 以计算标准差")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.set_defaults(batch_size=32, workers=0, download=False)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("计算样本标准差至少需要两次重复")
    if args.output.exists():
        parser.error("结果已存在，请用 --output 选择新路径")
    for path in [*args.checkpoints, args.distribution]:
        if not path.is_file():
            parser.error(f"未找到文件 {path}")
    torch.manual_seed(args.seed)
    rows = []
    for checkpoint in args.checkpoints:
        rows.extend(diagnose(args, checkpoint))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"各次结果已保存至 {args.output}")


if __name__ == "__main__":
    main()
