"""CIFAR-10 半批 PGD 训练。默认训练 B1、B2、C1、C2，--feedback 运行模型反馈对照。"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import Subset

from adv_generator.conditional_pfd import balanced_indices, confusion_vectors, local_sample
from diagnose_conditional import build_bank, frozen_model
from robust_cifar10 import (
    build_model, cifar10, evaluate, make_loader, pgd, save_checkpoint, split_indices, train_epoch,
)


METHODS = ("B1", "B2", "C1", "C2")
FEEDBACK = ("Clean", "B2-Random", "B2-Hard", "Gaussian-Hard")
POOL_METHODS = FEEDBACK + ("Gaussian-Random",)


class IndexedSubset(Subset):
    """返回原数据集索引，使乱序训练后仍能查表和排除自身。"""

    def __getitem__(self, i):
        index = self.indices[i]
        image, label = self.dataset[index]
        return image, label, index

    def __getitems__(self, indices):
        return [self[i] for i in indices]


def prepare(args, data, teacher):
    train, val = split_indices(data, args.split_seed, args.val_size)
    if len(train) < args.batch_size:
        raise ValueError("训练子集不足一个批次")
    selected = balanced_indices(data.targets, train, args.per_class, args.bank_seed)
    # 同一训练子集构建参考库和近邻表，验证图不参与检索、采样或训练。
    ref_loader = make_loader(Subset(data, selected), args)
    deltas, labels, logits = build_bank(teacher, ref_loader, args.device, args.eps / 255)
    refs = torch.tensor(selected)
    class_rows = torch.stack([torch.where(labels == c)[0] for c in range(10)])
    # 反馈实验只使用随机同类参考，不需要逐张计算训练图的教师近邻。
    if all(m in POOL_METHODS for m in args.methods):
        return train, val, (deltas.to(args.device), refs, class_rows, None)
    ref_q = confusion_vectors(logits, labels, args.temperature)
    # 输入沿用基线的 ToTensor，无随机裁剪。固定教师下每张训练图只需检索一次。
    nearest = torch.full((len(data), args.k), -1, dtype=torch.long)
    with torch.no_grad():
        for x, y, idx in make_loader(IndexedSubset(data, train), args):
            q = confusion_vectors(teacher(x.to(args.device)).cpu(), y, args.temperature)
            pool = class_rows[y]
            scores = (q[:, None] * ref_q[pool]).sum(2)
            scores.masked_fill_(refs[pool] == idx[:, None], -torch.inf)
            nearest[idx] = pool.gather(1, scores.topk(args.k, dim=1).indices)
    if (nearest[train] < 0).any() or (refs[nearest[train]] == torch.tensor(train)[:, None]).any():
        raise RuntimeError("近邻表不完整或包含查询图本身")
    return train, val, (deltas.to(args.device), refs, class_rows, nearest)


def random_neighbors(class_rows, refs, labels, indices, k, rng):
    # B1/B2 每批重新抽取同类 K 个参考，且禁止训练参考图复用自身的 FGSM。
    pool = class_rows[labels]
    ranks = torch.rand(pool.shape, generator=rng)
    ranks.masked_fill_(refs[pool] == indices[:, None], -torch.inf)
    return pool.gather(1, ranks.topk(k, dim=1).indices)


class MixedBatches:
    """沿用基线的训练顺序和半批 PGD 随机分组，另半批使用条件扰动。"""

    def __init__(self, args, method, loader, attack, bank):
        self.args, self.method, self.loader, self.attack = args, method, loader, attack
        self.deltas, self.refs, self.class_rows, self.nearest = bank
        self.split_rng = torch.Generator().manual_seed(args.seed)
        self.bank_rng = torch.Generator().manual_seed(args.seed + 1)
        self.draw_rng = torch.Generator(device=args.device).manual_seed(args.seed + 2)
        # 按原图索引缓存首次用于条件增强的同类参考。缓存只属于本次训练，跨轮保留。
        self.fixed_rows = torch.full_like(self.nearest, -1) if method == "B2-fixed" else None

    @torch.no_grad()
    def augment(self, x, labels, indices):
        k, eps = self.args.k, self.args.eps / 255
        if self.method.startswith("B"):
            rows = random_neighbors(self.class_rows, self.refs, labels, indices, k, self.bank_rng)
            if self.fixed_rows is not None:
                # 每批仍和 B2 消耗相同的随机数，保证晚些首次出现的图也与 B2 配对。
                # 仅固定参考图集合，下面的高斯系数每次重抽。
                unseen = self.fixed_rows[indices, 0] < 0
                self.fixed_rows[indices[unseen]] = rows[unseen]
                rows = self.fixed_rows[indices]
        else:
            rows = self.nearest[indices]
        rows = rows.to(x.device)
        if self.method.endswith("1"):
            position = torch.randint(k, (len(x),), device=x.device, generator=self.draw_rng)
            delta = self.deltas[rows[torch.arange(len(x), device=x.device), position]]
        else:
            coef = torch.randn(len(x), k, device=x.device, generator=self.draw_rng)
            delta = local_sample(self.deltas[rows], coef, self.args.scale)
        return self.record(x, (x + delta.clamp(-eps, eps)).clamp(0, 1))

    def record(self, x, result):
        # 只统计实际送给学生训练的另一半图像，Clean 组的扰动为零。
        actual = (result - x).flatten(1) * 255
        self.total += torch.stack([actual.abs().amax(1).sum(), actual.square().mean(1).sqrt().sum()])
        self.count += len(x)
        return result

    def __iter__(self):
        self.count = 0
        self.total = torch.zeros(2, dtype=torch.float64, device=self.args.device)
        for x, y, idx in self.loader:
            order = torch.randperm(len(x), generator=self.split_rng)
            first, other = order[:len(x)//2], order[len(x)//2:]
            images, labels = x.to(self.args.device), y.to(self.args.device)
            p, r = first.to(images.device), other.to(images.device)
            # PGD 始终针对当前学生模型，参考教师不参与学生梯度更新。
            images[p] = self.attack(images[p], labels[p])
            images[r] = self.augment(images[r], y[other], idx[other])
            yield images, labels


@torch.no_grad()
def select_hard(model, pool, labels, batch_size):
    """每张图独立选出真类交叉熵最大的候选，不更新 BN 统计量或模型权重。"""
    n, count = pool.shape[:2]
    was_training = model.training
    model.eval()
    try:
        # 分块前向，限制显存。候选排列与 repeat_interleave 的标签一一对应。
        scores = torch.cat([model(z) for z in pool.flatten(0, 1).split(batch_size)])
        losses = torch.nn.functional.cross_entropy(
            scores, labels.repeat_interleave(count), reduction="none").view(n, count)
        return pool[torch.arange(n, device=pool.device), losses.argmax(dim=1)]
    finally:
        model.train(was_training)


class FeedbackBatches(MixedBatches):
    """沿用相同的半批 PGD。另半批在原始预算下进行候选筛选。"""

    def __init__(self, args, method, loader, attack, bank, student):
        super().__init__(args, method, loader, attack, bank)
        self.student = student
        # 位置抽样使用独立随机流，B2-Random 和 B2-Hard 可逐批重现相同候选。
        self.pick_rng = torch.Generator(device=args.device).manual_seed(args.seed + 3)
        if method.startswith("Gaussian"):
            self.sigma = self.deltas.square().mean().sqrt()

    @torch.no_grad()
    def augment(self, x, labels, indices):
        if self.method == "Clean":
            return self.record(x, x)
        k, eps = self.args.k, self.args.eps / 255
        use_b2 = self.method.startswith("B2")
        if use_b2:
            # 每张训练图从同类参考中抽 K 张，排除自身，四个候选共用同一组参考。
            rows = random_neighbors(self.class_rows, self.refs, labels, indices, k, self.bank_rng)
            refs = self.deltas[rows.to(x.device)]
        candidates = []
        for _ in range(self.args.count):
            if use_b2:
                coef = torch.randn(len(x), k, device=x.device, generator=self.draw_rng)
                delta = local_sample(refs, coef, self.args.scale)
            else:
                delta = self.sigma * torch.randn(x.shape, device=x.device, generator=self.draw_rng)
            candidates.append((x + delta.clamp(-eps, eps)).clamp(0, 1))
        pool = torch.stack(candidates, dim=1)
        if self.method.endswith("-Hard"):
            result = select_hard(self.student, pool, labels.to(x.device), self.args.batch_size)
        else:
            pos = torch.randint(self.args.count, (len(x),), device=x.device, generator=self.pick_rng)
            result = pool[torch.arange(len(x), device=x.device), pos]
        return self.record(x, result)


def train_one(args, method, data, train, val, bank):
    # 每个方法重置初始化、数据顺序、PGD 随机起点，防止前一组消耗随机数。
    torch.manual_seed(args.seed)
    model = build_model(args.device)
    train_loader = make_loader(IndexedSubset(data, train), args, training=True)
    val_loader = make_loader(Subset(data, val), args)
    attack = pgd(model, args, args.train_pgd_steps)
    if method in POOL_METHODS:
        batches = FeedbackBatches(args, method, train_loader, attack, bank, model)
    else:
        batches = MixedBatches(args, method, train_loader, attack, bank)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-6)
    criterion = torch.nn.CrossEntropyLoss()
    folder = args.output / method
    folder.mkdir()
    settings = json.loads(json.dumps(vars(args), default=str))
    settings.update(method="pgd-clean" if method == "Clean" else "pgd-" + method, output=str(folder))
    history = []
    with (folder / "metrics.csv").open("x", encoding="utf-8", newline="") as log:
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            # 扰动已由 MixedBatches 加入，复用原优化循环，不进行第二次增强。
            loss = train_epoch(model, batches, optimizer, criterion, None, 0, args.device)
            linf, rms = (batches.total / batches.count).tolist()
            seconds = perf_counter() - start
            metrics = evaluate(model, val_loader, args, args.device)
            row = dict(epoch=epoch, train_loss=loss, **metrics, conditional_count=batches.count,
                       linf_255=linf, rms_255=rms, train_seconds=seconds)
            if epoch == 1:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            state = dict(task="cifar10-classification", model=model.state_dict(),
                         settings=settings, val_metrics=metrics, epoch=epoch)
            if not history or metrics["pgd_robust_acc"] > best["pgd_robust_acc"]:
                best = row
                save_checkpoint(state, folder / "best.pt")
            save_checkpoint(state, folder / "last.pt")
            history.append(row)
            print(f"{method} {epoch:02d} | clean {metrics['clean_acc']:.2%} | "
                  f"FGSM {metrics['fgsm_robust_acc']:.2%} | PGD {metrics['pgd_robust_acc']:.2%} | "
                  f"RMS {rms:.4f}", flush=True)
    tail = history[-5:]
    return dict(method=method, best_epoch=best["epoch"], clean_acc=best["clean_acc"],
                fgsm_robust_acc=best["fgsm_robust_acc"], pgd_robust_acc=best["pgd_robust_acc"],
                tail_pgd=sum(r["pgd_robust_acc"] for r in tail) / len(tail),
                mean_rms_255=sum(r["rms_255"] for r in history) / len(history),
                train_seconds=sum(r["train_seconds"] for r in history))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/cifar10_official"))
    parser.add_argument("--reference", type=Path, default=Path("results/official_pgd/best.pt"))
    groups = parser.add_mutually_exclusive_group()
    groups.add_argument("--methods", nargs="+", choices=METHODS + ("B2-fixed",) + POOL_METHODS,
                        help="指定一个或多个方法。B2-fixed 固定每张图首次抽到的 K 个同类参考")
    groups.add_argument("--feedback", action="store_true",
                        help="依次训练半批 PGD 配合 Clean、B2-Random、B2-Hard、Gaussian-Hard")
    parser.add_argument("--count", type=int, default=4, help="反馈实验中每张图的候选数量")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--bank-seed", type=int, default=3407)
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--scale", type=float, default=1.)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.set_defaults(download=False, workers=0, lr=2e-4, train_pgd_steps=10, eval_pgd_steps=20)
    args = parser.parse_args()
    args.methods = args.methods or list(FEEDBACK if args.feedback else METHODS)
    feedback_run = any(m in POOL_METHODS for m in args.methods)
    prefix = "feedback_train" if feedback_run else "conditional_train"
    args.output = args.output or Path(f"results/{prefix}_{args.seed}")
    if args.count < 1:
        parser.error("候选数量必须为正")
    if feedback_run:
        # 与首轮配对复核保持一致。遇到不支持的算子直接报告。
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    args.deterministic = torch.are_deterministic_algorithms_enabled()
    if args.output.exists() or len(set(args.methods)) != len(args.methods):
        parser.error("输出目录已存在或方法重复。请指定新目录并检查 --methods")
    if not (2 <= args.k < args.per_class and args.epochs > 0 and args.batch_size >= 2):
        parser.error("要求 2 ≤ K < 每类参考数，epochs > 0，batch-size ≥ 2")
    if not (0 < args.temperature < math.inf and 0 <= args.scale < math.inf):
        parser.error("temperature 必须为正有限数，scale 必须为非负有限数")
    start = perf_counter()
    teacher, cfg, args.reference_epoch = frozen_model(args.reference, args.device)
    args.split_seed, args.val_size = cfg["split_seed"], cfg["val_size"]
    args.eps, args.pgd_alpha = cfg["eps"], cfg["pgd_alpha"]
    data = cifar10(args, train=True)
    print(f"正在用 {args.reference} 构建训练参考库，实验组 {args.methods}", flush=True)
    train, val, bank = prepare(args, data, teacher)
    del teacher
    config = dict(vars(args), reference_indices=bank[1].tolist(), prepare_seconds=perf_counter()-start)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    with (args.output / "summary.csv").open("x", newline="", encoding="utf-8") as log:
        for i, method in enumerate(args.methods):
            result = train_one(args, method, data, train, val, bank)
            if i == 0:
                writer = csv.DictWriter(log, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            log.flush()
            print(f"{method} 最佳轮次 {result['best_epoch']}，验证 PGD {result['pgd_robust_acc']:.2%}，"
                  f"末尾最多五轮平均 {result['tail_pgd']:.2%}", flush=True)
    print(f"汇总已保存至 {args.output / 'summary.csv'}")


if __name__ == "__main__":
    main()
