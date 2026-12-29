"""验证集诊断。比较同一批候选中随机选择与按冻结目标模型交叉熵选择。"""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from adv_generator.conditional_pfd import balanced_indices, local_sample
from diagnose_conditional import build_bank, frozen_model, predict, save_csv
from diagnose_pfd import match_rms
from robust_cifar10 import cifar10, make_loader, split_indices


PAIRS = (("B2-Hard", "B2-Random"), ("Gaussian-Hard", "Gaussian-Random"),
         ("B2-Hard", "Gaussian-Hard"), ("B2-Random", "Gaussian-Random"),
         ("B2-Random", "B2"))


def candidates(x, refs, eps, count, sigma, draws, noise):
    # 每张图只抽一次同类参考集合。候选之间仅重抽系数，保持局部分布不变。
    raw = {}
    for j in range(count):
        coef = torch.randn(refs.shape[:2], device=x.device, generator=draws)
        delta = local_sample(refs, coef, 1.)
        gaussian = sigma * torch.randn(x.shape, device=x.device, generator=noise)
        for name, d in (("B2", delta), ("Gaussian", gaussian)):
            raw[name, j] = (x + d.clamp(-eps, eps)).clamp(0, 1)
    # 先逐图匹配全部候选，再分别给两种模式打分，避免先选后缩改变排序。
    return {"raw": raw, "matched": match_rms(x, raw)}


def score_pool(x, y, clean, pool, logits, random_pos, family):
    """pool 与 logits 前两维为图像、候选。只复用已算出的分数，不重复前向。"""
    n, count = pool.shape[:2]
    row = torch.arange(n, device=x.device)
    losses = F.cross_entropy(logits.flatten(0, 1), y.repeat_interleave(count),
                             reduction="none").view(n, count)
    clean_loss = F.cross_entropy(clean, y, reduction="none")
    correct = clean.argmax(1).eq(y)
    flipped = correct[:, None] & logits.argmax(2).ne(y[:, None])
    choices = {family + "-Random": random_pos, family + "-Hard": losses.argmax(1)}
    if family == "B2":
        # 固定取第一个候选，等价于一次无反馈采样。它与随机选取的期望相同。
        choices["B2"] = torch.zeros_like(random_pos)
    result = {}
    for name, idx in choices.items():
        delta = (pool[row, idx] - x).flatten(1) * 255
        # any_flips 是候选池内至少有一次翻错的图数，可区分生成与选择瓶颈。
        result[name] = torch.stack([
            correct.sum(), flipped[row, idx].sum(), flipped.any(1).sum(),
            (losses[row, idx] - clean_loss).sum(), delta.abs().amax(1).sum(),
            delta.square().mean(1).sqrt().sum(),
        ]).double()
    return result


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def run_seed(args, seed, images, labels, bank, class_rows, targets, eps):
    device = args.device
    # 独立随机流保证随机位置不受候选内容或模型影响，两个分布共用位置。
    select, draws, noise, pick = [torch.Generator(device=device).manual_seed(seed + i * 1000003)
                                  for i in range(4)]
    # 单位为 [0,1] 像素值，截断前的高斯二阶矩与参考库平均二阶矩一致。
    sigma = bank.square().mean().sqrt()
    totals, times = {}, {}
    for start in range(0, len(images), args.batch_size):
        sl = slice(start, start + args.batch_size)
        x, y = images[sl].to(device), labels[sl].to(device)
        same = class_rows[y]
        ranks = torch.rand(same.shape, device=device, generator=select)
        refs = bank[same.gather(1, ranks.topk(args.k, dim=1).indices)]
        pos = torch.randint(args.count, (len(x),), device=device, generator=pick)
        modes = candidates(x, refs, eps, args.count, sigma, draws, noise)
        for mode, items in modes.items():
            for family in ("B2", "Gaussian"):
                pool = torch.stack([items[family, j] for j in range(args.count)], dim=1)
                for path, (model, clean) in targets.items():
                    # 同一批候选分别由各目标模型自行打分。记录整个池的纯前向耗时。
                    sync(device)
                    begin = perf_counter()
                    logits = torch.cat([model(z) for z in pool.flatten(0, 1).split(args.batch_size)])
                    sync(device)
                    key = path, mode, family
                    times[key] = times.get(key, 0.) + perf_counter() - begin
                    metrics = score_pool(x, y, clean[sl].to(device), pool,
                                         logits.view(len(x), args.count, -1), pos, family)
                    for name, values in metrics.items():
                        key = path, mode, name
                        totals[key] = totals.get(key, 0) + values
    rows = []
    n = len(images)
    for (path, mode, name), values in totals.items():
        correct, flips, any_flips, ce, linf, rms = values.tolist()
        if not correct:
            raise ValueError(f"{path} 无干净预测正确的图像")
        rows.append(dict(checkpoint=str(path), seed=seed, mode=mode, method=name, n=n,
                         clean_correct=int(correct), flips=int(flips), asr_pct=100 * flips / correct,
                         pool_asr_pct=100 * any_flips / correct, delta_ce=ce / n,
                         linf_255=linf / n, rms_255=rms / n))
    timing = [dict(checkpoint=str(path), seed=seed, mode=mode, family=family,
                   forward_images=n * args.count, pool_forward_seconds=seconds)
              for (path, mode, family), seconds in times.items()]
    return rows, timing


def summarize(args, rows):
    summary, paired = [], []
    for path in args.checkpoints:
        for mode in ("raw", "matched"):
            groups = {}
            for r in rows:
                if r["checkpoint"] == str(path) and r["mode"] == mode:
                    groups.setdefault(r["method"], {})[r["seed"]] = r
            base = dict(checkpoint=str(path), mode=mode, repeats=args.repeats)
            print(f"\n{path}  {mode}  干净正确 {next(iter(groups['B2'].values()))['clean_correct']} 张")
            print("组别              ASR(%)  平均翻错  池内任一翻错(%)      ΔCE   RMS×255")
            for name in ("B2", "B2-Random", "B2-Hard", "Gaussian-Random", "Gaussian-Hard"):
                data = list(groups[name].values())
                item = dict(base, method=name, n=data[0]["n"], clean_correct=data[0]["clean_correct"])
                for field in ("asr_pct", "flips", "pool_asr_pct", "delta_ce", "linf_255", "rms_255"):
                    item[field] = mean(r[field] for r in data)
                item["sd_pp"] = stdev(r["asr_pct"] for r in data) if len(data) > 1 else None
                summary.append(item)
                print(f"{name:16} {item['asr_pct']:7.3f} {item['flips']:8.1f}"
                      f" {item['pool_asr_pct']:12.3f} {item['delta_ce']:12.6f} {item['rms_255']:8.4f}")
            for left, right in PAIRS:
                pairs = [(r, groups[right][s]) for s, r in groups[left].items()]
                gaps = [a["asr_pct"] - b["asr_pct"] for a, b in pairs]
                wins = sum(g > 0 for g in gaps)
                paired.append(dict(base, left=left, right=right, asr_gap_pp=mean(gaps),
                                   sd_pp=stdev(gaps) if len(gaps) > 1 else None, positive_seeds=wins,
                                   delta_ce_gap=mean(a["delta_ce"] - b["delta_ce"] for a, b in pairs)))
                print(f"{left} − {right}  ASR {mean(gaps):+.3f} pp  正差 {wins}/{len(gaps)}")
    save_csv(args.output / "summary.csv", summary)
    save_csv(args.output / "paired.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/cifar10_official"))
    parser.add_argument("--reference", type=Path, default=Path("results/official_pgd/best.pt"))
    parser.add_argument("--checkpoints", nargs="+", type=Path, default=[
        Path("results/official_pgd-clean/best.pt"), Path("results/official_pgd/best.pt")])
    parser.add_argument("--output", type=Path, default=Path("results/feedback_v1"))
    parser.add_argument("--count", type=int, default=4, help="每个分布的候选数")
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--bank-seed", type=int, default=3407)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.set_defaults(workers=0, download=False)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出目录已存在，请更换 --output")
    if min(args.count, args.batch_size, args.repeats) < 1 or not 2 <= args.k <= args.per_class:
        parser.error("候选数、批量大小、重复次数须为正，且 2 ≤ K ≤ 每类参考数")
    if len(set(p.resolve() for p in args.checkpoints)) != len(args.checkpoints):
        parser.error("目标检查点重复")
    torch.manual_seed(args.seed)
    teacher, cfg, epoch = frozen_model(args.reference, args.device)
    eps = cfg["eps"] / 255
    data = cifar10(args, train=True)
    train, val = split_indices(data, cfg["split_seed"], cfg["val_size"])
    selected = balanced_indices(data.targets, train, args.per_class, args.bank_seed)
    if set(selected).intersection(val):
        raise ValueError("训练参考图与验证集重叠")
    bank, bank_y, _ = build_bank(teacher, make_loader(Subset(data, selected), args), args.device, eps)
    bank = bank.to(args.device)
    class_rows = torch.stack([torch.where(bank_y == c)[0] for c in range(10)]).to(args.device)
    images, labels = (torch.cat(parts) for parts in zip(*make_loader(Subset(data, val), args)))
    targets, epochs = {}, {}
    for path in args.checkpoints:
        if path.resolve() == args.reference.resolve():
            model, settings, number = teacher, cfg, epoch
        else:
            model, settings, number = frozen_model(path, args.device)
        for key in ("eps", "val_size", "split_seed"):
            if settings[key] != cfg[key]:
                raise ValueError(f"{path} 的 {key} 与参考模型不一致")
        targets[path] = model, predict(model, images, args)
        epochs[str(path)] = number
    config = dict(vars(args), reference_indices=selected, reference_epoch=epoch, target_epochs=epochs,
                  eps_255=cfg["eps"], split_seed=cfg["split_seed"], val_size=len(val),
                  gaussian_std_255=bank.square().mean().sqrt().item() * 255)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    print(f"参考 {len(selected)} 张，验证 {len(val)} 张，每组 {args.count} 个候选", flush=True)
    rows, timings = [], []
    for seed in range(args.seed, args.seed + args.repeats):
        result, timing = run_seed(args, seed, images, labels, bank, class_rows, targets, eps)
        save_csv(args.output / f"seed_{seed}.csv", result)
        rows.extend(result)
        timings.extend(timing)
        print(f"采样种子 {seed} 完成", flush=True)
    save_csv(args.output / "timing.csv", timings)
    summarize(args, rows)
    print(f"已保存至 {args.output}")


if __name__ == "__main__":
    main()
