"""在 CIFAR-10 验证集比较参考选择和局部分布采样，不更新模型权重。"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.utils.data import Subset
from torchattacks import FGSM

from adv_generator.conditional_pfd import (
    balanced_indices, conditional_candidates, confusion_vectors, select_neighbors,
)
from adv_generator.pfd_cifar10 import PFDSampler
from diagnose_pfd import match_rms, measure
from robust_cifar10 import cifar10, load_classifier, make_loader, split_indices


PAIRS = (("B1", "A1"), ("B2", "A2"), ("C1", "B1"), ("C2", "B2"), ("C2", "C1"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/cifar10_official"))
    parser.add_argument("--reference", type=Path, default=Path("results/official_clean/last.pt"),
                        help="生成训练参考图 FGSM 扰动的冻结模型")
    parser.add_argument("--feature-reference", type=Path,
                        help="计算参考图与查询图混淆向量的模型，省略时沿用 --reference")
    parser.add_argument("--checkpoints", type=Path, nargs="+", default=[
        Path("results/official_clean/last.pt"), Path("results/official_pgd/best.pt")])
    parser.add_argument("--output", type=Path, default=Path("results/conditional_v1"))
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--scale", type=float, default=1.0, help="局部采样公式中的 λ")
    parser.add_argument("--bank-seed", type=int, default=3407, help="固定训练参考集")
    parser.add_argument("--seed", type=int, default=3407, help="候选采样的起始种子")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.set_defaults(download=False, workers=0)
    args = parser.parse_args()
    args.feature_reference = args.feature_reference or args.reference
    if not 2 <= args.k < args.per_class:
        parser.error("要求 2 ≤ K < 每类参考数，否则协方差退化或 B、C 参考集合相同")
    if args.batch_size < 1 or args.repeats < 1:
        parser.error("batch-size 和 repeats 必须为正整数")
    if not (0 < args.temperature < math.inf and 0 <= args.scale < math.inf):
        parser.error("temperature 必须为正有限数，scale 必须为非负有限数")
    if len(set(args.checkpoints)) != len(args.checkpoints):
        parser.error("评估检查点重复")
    if args.output.exists():
        parser.error("输出目录已存在，请指定新的 --output")
    for path in [args.reference, args.feature_reference, *args.checkpoints]:
        if not path.is_file():
            parser.error(f"找不到检查点 {path}")
    return args


def frozen_model(path, device):
    model, state = load_classifier(path, device)
    return model.eval().requires_grad_(False), state["settings"], state["epoch"]


def build_bank(model, loader, device, eps, feature_model=None):
    # FGSM 只在训练参考图上计算输入梯度，验证集仅经过前向推理。
    if feature_model is None:
        feature_model = model
    attack = FGSM(model, eps=eps)
    batches = []
    for images, labels in loader:
        x = images.to(device)
        with torch.no_grad():
            logits = feature_model(x).cpu()
        delta = (attack(x, labels.to(device)) - x).detach().cpu()
        batches.append((delta, labels, logits))
    return tuple(torch.cat(parts) for parts in zip(*batches))


@torch.no_grad()
def predict(model, images, args):
    return torch.cat([model(x.to(args.device)).cpu() for x in images.split(args.batch_size)])


def save_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def similarity_stats(similarity, neighbors, seed):
    # A 允许异类，真实类被屏蔽的位置不同，故只比较 B 与 C 的相似度分布。
    row = {"seed": seed}
    for name in ("B", "C"):
        values = similarity.gather(1, neighbors[name]).flatten()
        row[name + "_mean"] = values.mean().item()
        for p in (10, 50, 90):
            row[f"{name}_p{p}"] = values.quantile(p / 100).item()
    return row


@torch.no_grad()
def run_seed(args, seed, images, labels, bank, neighbors, controls, targets, eps):
    # 模型比较共享已生成的图像。对照单独使用随机数流，避免影响六个主实验。
    rng = torch.Generator(device=args.device).manual_seed(seed)
    extra_rng = {name: torch.Generator(device=args.device).manual_seed(seed)
                 for name in controls}
    totals = {}
    for start in range(0, len(images), args.batch_size):
        sl = slice(start, start + args.batch_size)
        x, y = images[sl].to(args.device), labels[sl].to(args.device)
        indices = {name: ids[sl].to(args.device) for name, ids in neighbors.items()}
        raw = conditional_candidates(x, bank, indices, eps, args.scale, rng)
        for name, sampler in controls.items():
            raw[name] = sampler(x, eps, generator=extra_rng[name])
        # 对同一张图的八种实际扰动统一匹配 RMS，强度目标只依赖扰动本身。
        for mode, group in (("raw", raw), ("matched", match_rms(x, raw))):
            for path, (model, clean) in targets.items():
                logits = clean[sl].to(args.device)
                for name, candidate in group.items():
                    key = path, mode, name
                    totals[key] = totals.get(key, 0) + measure(model, x, y, logits, candidate)
    rows = []
    n = len(images)
    for (path, mode, name), total in totals.items():
        correct, flips, ce, drop, linf, rms, nonzero = total.tolist()
        if not correct:
            raise ValueError(f"{path} 没有干净预测正确的图像，无法计算 ASR")
        rows.append(dict(checkpoint=str(path), seed=seed, mode=mode, method=name,
                         n=n, clean_correct=int(correct), flips=int(flips),
                         asr_pct=100 * flips / correct, delta_ce=ce / n,
                         true_prob_drop_pp=100 * drop / n, linf_255=linf / n,
                         rms_255=rms / n, nonzero_pct=100 * nonzero / n))
    return rows


def summarize(rows, args):
    summary, comparisons = [], []
    for path in args.checkpoints:
        for mode in ("raw", "matched"):
            groups = {}
            for row in rows:
                if row["checkpoint"] == str(path) and row["mode"] == mode:
                    groups.setdefault(row["method"], {})[row["seed"]] = row
            print(f"\n{path}  {mode}  正确 {next(iter(groups['A1'].values()))['clean_correct']} 张")
            print("组别         ASR(%)    SD(pp)  平均翻错数     ΔCE       RMS_255")
            for name, by_seed in groups.items():
                scores = [r["asr_pct"] for r in by_seed.values()]
                sd = stdev(scores) if len(scores) > 1 else None
                item = dict(checkpoint=str(path), mode=mode, method=name, repeats=len(scores),
                            asr_pct=mean(scores), asr_sd_pp=sd)
                for key in ("flips", "delta_ce", "true_prob_drop_pp", "linf_255", "rms_255", "nonzero_pct"):
                    item[key] = mean(r[key] for r in by_seed.values())
                summary.append(item)
                sd_text = f"{sd:.3f}" if sd is not None else "-"
                print(f"{name:10} {item['asr_pct']:8.3f} {sd_text:>8} {item['flips']:10.1f}"
                      f" {item['delta_ce']:11.6f} {item['rms_255']:9.4f}")
            for left, right in PAIRS:
                # 先对同一种子求差，再计算差值的波动。不能把两组标准差直接相减。
                pairs = [(a, groups[right][seed]) for seed, a in groups[left].items()]
                gaps = [a["asr_pct"] - b["asr_pct"] for a, b in pairs]
                ce = mean(a["delta_ce"] - b["delta_ce"] for a, b in pairs)
                wins = sum(gap > 0 for gap in gaps)
                comparisons.append(dict(checkpoint=str(path), mode=mode, pair=f"{left}-{right}",
                                        asr_gap_pp=mean(gaps), sd_pp=stdev(gaps) if len(gaps)>1 else None,
                                        delta_ce_gap=ce, positive_seeds=wins, repeats=len(gaps)))
                print(f"{left}-{right}  ASR {mean(gaps):+.3f} pp  ΔCE {ce:+.6f}  正差 {wins}/{len(gaps)}")
    save_csv(args.output / "summary.csv", summary)
    save_csv(args.output / "paired.csv", comparisons)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    reference, cfg, epoch = frozen_model(args.reference, args.device)
    eps = cfg["eps"] / 255
    # 三种角色可以共享同一份权重。切换混淆向量来源时，不改变 FGSM 的来源。
    loaded = {args.reference.resolve(): (reference, cfg, epoch)}
    for path in [args.feature_reference, *args.checkpoints]:
        if path.resolve() in loaded:
            continue
        model, settings, number = frozen_model(path, args.device)
        for key in ("split_seed", "val_size", "eps"):
            if settings[key] != cfg[key]:
                raise ValueError(f"{path} 的 {key} 与参考模型不一致")
        loaded[path.resolve()] = (model, settings, number)
    feature_model, _, feature_epoch = loaded[args.feature_reference.resolve()]
    epochs = {str(path): loaded[path.resolve()][2] for path in args.checkpoints}

    data = cifar10(args, train=True)
    train, val = split_indices(data, cfg["split_seed"], cfg["val_size"])
    selected = balanced_indices(data.targets, train, args.per_class, args.bank_seed)
    if set(selected).intersection(val):
        raise ValueError("参考集和验证集发生重叠")
    print(f"扰动来源 {args.reference}，混淆向量来源 {args.feature_reference}，"
          f"训练参考 {len(selected)} 张，验证 {len(val)} 张", flush=True)
    deltas, bank_labels, bank_logits = build_bank(
        reference, make_loader(Subset(data, selected), args), args.device, eps, feature_model)
    # 两个附加对照也从同一批训练图拟合，不加载上一轮使用不同参考样本的分布文件。
    params = PFDSampler.fit(deltas)
    controls = {name: PFDSampler(params, args.device, variant=name)
                for name in ("original", "gaussian")}
    bank = deltas.to(args.device)
    images, labels = (torch.cat(parts) for parts in zip(*make_loader(Subset(data, val), args)))
    # 邻居检索两端必须在同一特征空间。各评估模型仍用自身的原图预测计算 ASR。
    query_logits = predict(feature_model, images, args)
    targets = {}
    for path in args.checkpoints:
        model = loaded[path.resolve()][0]
        clean = query_logits if model is feature_model else predict(model, images, args)
        targets[path] = (model, clean)
    q = confusion_vectors(query_logits, labels, args.temperature)
    ref_q = confusion_vectors(bank_logits, bank_labels, args.temperature)
    similarity = q @ ref_q.T

    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), split_seed=cfg["split_seed"], val_size=len(val), eps_255=cfg["eps"],
                  reference_epoch=epoch, feature_epoch=feature_epoch,
                  target_epochs=epochs, reference_indices=selected)
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    rows, similarities = [], []
    for seed in range(args.seed, args.seed + args.repeats):
        groups = select_neighbors(similarity, labels, bank_labels, args.k,
                                  torch.Generator().manual_seed(seed))
        similarities.append(similarity_stats(similarity, groups, seed))
        result = run_seed(args, seed, images, labels, bank, groups, controls, targets, eps)
        save_csv(args.output / f"seed_{seed}.csv", result)
        rows.extend(result)
        print(f"种子 {seed} 完成，同类随机与近邻平均余弦相似度"
              f" {similarities[-1]['B_mean']:.7f} / {similarities[-1]['C_mean']:.7f}", flush=True)
    save_csv(args.output / "similarity.csv", similarities)
    summarize(rows, args)
    print(f"结果目录 {args.output}")


if __name__ == "__main__":
    main()
