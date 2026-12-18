"""训练和评估 CIFAR-10 十分类基线。原 PFD 检测入口仍为 main.py。"""

import argparse
import csv
from collections import Counter
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchattacks import AutoAttack, FGSM, PGD
from torchvision import datasets, transforms

from adv_generator.pfd_cifar10 import PFD_VARIANTS, PFDSampler
from networks.xception_net import xception_net


MIXED_METHODS = ("pgd-clean", "pgd-pfd")
PFD_METHODS = ("pfd", "pgd-pfd")
CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


class Cifar10ImageFolder(datasets.ImageFolder):
    def __init__(self, root, transform, *, ignore_extra_dirs=False):
        self.ignore_extra_dirs = ignore_extra_dirs
        super().__init__(root=str(root), transform=transform)

    def find_classes(self, directory):
        found, _ = super().find_classes(directory)
        missing = sorted(set(CIFAR10_CLASSES) - set(found))
        extra = sorted(set(found) - set(CIFAR10_CLASSES))
        if missing or (extra and not self.ignore_extra_dirs):
            raise ValueError(f"{directory} 的 CIFAR-10 类别目录不匹配。缺少：{missing}，额外：{extra}")
        if extra:
            print(f"忽略 {directory} 下的额外目录：{', '.join(extra)}", flush=True)
        # 在 ImageFolder 分配标签前限定十类，额外目录不会改变 truck 等类别的索引。
        return list(CIFAR10_CLASSES), {name: index for index, name in enumerate(CIFAR10_CLASSES)}


def build_model(device):
    # 归一化放进模型。数据集、PFD 和白盒评估始终使用 [0, 1] 像素。
    return nn.Sequential(
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
        xception_net(num_classes=10, backbone_pretrained=False),
    ).to(device)


def cifar10(args, train):
    root = args.data_root
    transform = transforms.ToTensor()
    if not (root / "cifar-10-batches-py").is_dir() and (
        (root / "train").is_dir() or (root / "test").is_dir()
    ):
        split_root = root / ("train" if train else "test")
        return Cifar10ImageFolder(
            split_root, transform,
            ignore_extra_dirs=not train and getattr(args, "ignore_extra_class_dirs", False),
        )

    return datasets.CIFAR10(
        root=str(root), train=train, transform=transform, download=args.download,
    )


def audit_data(args):
    """按与评估相同的类别映射统计图片，不移动或合并额外目录。"""
    for train, split, expected in ((True, "train", 5000), (False, "test", 1000)):
        data = cifar10(args, train)
        counts = Counter(data.targets)
        print(f"{split} 读取 {len(data)} 张，标准数量 {10 * expected} 张")
        for index, name in enumerate(CIFAR10_CLASSES):
            print(f"  {name:12} {counts[index]:5d}  差值 {counts[index] - expected:+d}")
        if isinstance(data, Cifar10ImageFolder):
            for folder in sorted(Path(data.root).iterdir()):
                if folder.is_dir() and folder.name not in CIFAR10_CLASSES:
                    extra_count = sum(
                        path.is_file() and path.suffix.lower() in datasets.folder.IMG_EXTENSIONS
                        for path in folder.rglob("*")
                    )
                    print(f"  已排除 {folder} 中的 {extra_count} 张图片")


def split_indices(dataset, split_seed, val_size):
    if not 0 < val_size < len(dataset):
        raise ValueError("val-size 必须大于 0 且小于 CIFAR-10 训练集样本数")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(split_seed))
    return indices[val_size:].tolist(), indices[:val_size].tolist()


def make_loader(dataset, args, *, training=False):
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=training, num_workers=args.workers,
        drop_last=training, generator=torch.Generator().manual_seed(args.seed),
    )


def pgd(model, args, steps):
    return PGD(
        model, eps=args.eps / 255, alpha=args.pgd_alpha / 255, steps=steps, random_start=True,
    )


def train_epoch(
    model, loader, optimizer, criterion, perturb, fraction, device, *,
    split_generator=None, complement=None, selection_generator=None,
):
    model.train()
    loss_sum = 0.0
    count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if split_generator is not None:
            # 两组共用独立的分组随机数，固定每批 PGD 数量及原图索引。
            order = torch.randperm(len(images), generator=split_generator).to(device)
            pgd_indices = order[:len(images) // 2]
            other_indices = order[len(images) // 2:]
            images[pgd_indices] = perturb(images[pgd_indices], labels[pgd_indices])
            if complement is not None:
                images[other_indices] = complement(images[other_indices])
        elif perturb is not None:
            selected = torch.rand(len(images), device=device, generator=selection_generator) < fraction
            if selected.any():
                images[selected] = perturb(images[selected], labels[selected])
        # 无论像素是否扰动，监督信号始终是同一张图的 CIFAR-10 类别。
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        count += len(labels)
    return loss_sum / count


def evaluate(model, loader, args, device, *, autoattack=False):
    model.eval()
    attacks = {
        "fgsm_robust_acc": FGSM(model, eps=args.eps / 255),
        "pgd_robust_acc": pgd(model, args, args.eval_pgd_steps),
    }
    if autoattack:
        held_out = AutoAttack(model, norm="Linf", eps=args.eps / 255, version="standard",
                              n_classes=10, seed=args.seed)

        def run_held_out(images, labels):
            # AutoAttack 内部会重置随机种子，隔离其状态以保持后续批次的 PGD 结果可比。
            with torch.random.fork_rng(devices=[images.device] if images.is_cuda else []):
                return held_out(images, labels)

        attacks["autoattack_robust_acc"] = run_held_out
    correct = dict.fromkeys(("clean_acc", *attacks), 0)
    count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean_correct = model(images).argmax(dim=1).eq(labels)
        correct["clean_acc"] += clean_correct.sum().item()
        for name, attack in attacks.items():
            # 针对当前模型重新生成评估扰动。评估仍用整个切分作分母。
            adv_images = attack(images, labels)
            with torch.no_grad():
                adv_correct = model(adv_images).argmax(dim=1).eq(labels)
            correct[name] += (clean_correct & adv_correct).sum().item()
        count += len(labels)
    return {name: total / count for name, total in correct.items()}


def load_classifier(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("task") != "cifar10-classification":
        raise ValueError(f"需要 CIFAR-10 十分类检查点，收到 {path}")
    model = build_model(device)
    model.load_state_dict(state["model"])
    return model, state


def save_checkpoint(state, path):
    # 先写临时文件，保存中断时仍能读取上一次完整的检查点。
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def fit_distribution(args, device):
    if args.output.exists():
        raise FileExistsError(f"分布文件已存在，请指定新路径：{args.output}")
    model, state = load_classifier(args.checkpoint, device)
    settings = state["settings"]
    if settings["method"] != "clean":
        raise ValueError("请使用 clean 基线的权重估计参考扰动分布")
    data = cifar10(args, train=True)
    train_indices, _ = split_indices(data, settings["split_seed"], settings["val_size"])
    if not 2 <= args.samples <= len(train_indices):
        raise ValueError("samples 必须至少为 2，且不能超过训练子集大小")
    selected = torch.randperm(
        len(train_indices), generator=torch.Generator().manual_seed(args.seed),
    )[:args.samples]
    reference = Subset(data, [train_indices[i] for i in selected.tolist()])
    model.eval()
    attack = FGSM(model, eps=args.eps / 255)
    deltas = []
    for images, labels in make_loader(reference, args):
        images, labels = images.to(device), labels.to(device)
        deltas.append((attack(images, labels) - images).cpu())
    distribution = PFDSampler.fit(torch.cat(deltas))
    distribution.update(
        task="pfd-cifar10-signed", eps=args.eps, split_seed=settings["split_seed"],
        val_size=settings["val_size"], samples=args.samples, reference_seed=args.seed,
        reference_checkpoint=str(args.checkpoint), reference_epoch=state["epoch"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        torch.save(distribution, out)
    print(f"已用 {args.samples} 个训练样本估计 FGSM 扰动分布：{args.output}")


def build_pfd_sampler(args, device):
    distribution = torch.load(args.distribution, map_location="cpu", weights_only=True)
    if distribution.get("task") != "pfd-cifar10-signed":
        raise ValueError("请使用 fit-distribution 生成的有符号 CIFAR-10 分布文件")
    for key in ("eps", "split_seed", "val_size"):
        if distribution[key] != getattr(args, key):
            raise ValueError(f"分布文件的 {key} 与本次训练配置不一致")

    mask = None
    if args.pfd_variant == "sparse":
        from adv_generator.pfd_mask import SparseMask

        # 创建辅助网络时恢复主随机数流，保持与 E1 相同的训练随机起点。
        with torch.random.fork_rng(devices=[]):
            reference, state = load_classifier(args.cam_checkpoint, device)
            settings = state["settings"]
            if settings["method"] != "clean" or any(
                settings[key] != getattr(args, key) for key in ("split_seed", "val_size")
            ):
                raise ValueError("Grad-CAM 需要同一训练集划分下的 clean 检查点")
            mask = SparseMask(reference, args.basnet_weights, device)
    return PFDSampler(distribution, device, variant=args.pfd_variant or "original", spatial_mask=mask)


def train(args, device):
    data = cifar10(args, train=True)
    train_indices, val_indices = split_indices(data, args.split_seed, args.val_size)
    if not 2 <= args.batch_size <= len(train_indices):
        raise ValueError("Xception 训练的 batch-size 必须在 2 和训练子集大小之间")
    train_loader = make_loader(Subset(data, train_indices), args, training=True)
    val_loader = make_loader(Subset(data, val_indices), args)
    model = build_model(device)
    perturb = None
    fraction = 0.0
    split_generator = None
    selection_generator = None
    complement = None
    sampler = None
    if args.method in ("pgd", *MIXED_METHODS):
        perturb = pgd(model, args, args.train_pgd_steps)
        fraction = 1.0
    if args.method in MIXED_METHODS:
        split_generator = torch.Generator().manual_seed(args.seed)
    if args.method in PFD_METHODS:
        sampler = build_pfd_sampler(args, device)
        print(f"PFD 实验组：{sampler.variant}", flush=True)
        if args.method == "pfd":
            # 显式做消融时，独立控制选图与噪声流。旧命令保留原有随机序列。
            noise_generator = None
            if args.pfd_variant:
                selection_generator = torch.Generator(device=device).manual_seed(args.seed + 1)
                noise_generator = torch.Generator(device=device).manual_seed(args.seed)
            perturb = lambda images, labels: sampler(images, args.eps / 255, generator=noise_generator)
            fraction = 0.5  # 沿用 CIFAR-10 DIS 的逐图随机替换。
        else:
            # PFD 的随机采样与在线 PGD 的随机起点使用不同的随机数流。
            pfd_generator = torch.Generator(device=device).manual_seed(args.seed)
            complement = partial(sampler, eps=args.eps / 255, generator=pfd_generator)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-6)
    criterion = nn.CrossEntropyLoss()
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    best = -1.0
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as log:
        fields = ["epoch", "train_loss", "clean_acc", "fgsm_robust_acc", "pgd_robust_acc"]
        if sampler is not None:
            fields.extend(["pfd_variant", *sampler.stats()])
            if sampler.spatial_mask is not None:
                fields.extend(sampler.spatial_mask.stats())
        writer = csv.DictWriter(log, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            if sampler is not None:
                sampler.reset_stats()
                if sampler.spatial_mask is not None:
                    sampler.spatial_mask.reset_stats()
            loss = train_epoch(
                model, train_loader, optimizer, criterion, perturb, fraction, device,
                split_generator=split_generator, complement=complement, selection_generator=selection_generator,
            )
            metrics = evaluate(model, val_loader, args, device)
            row = {"epoch": epoch, "train_loss": loss, **metrics}
            if sampler is not None:
                row.update(pfd_variant=sampler.variant, **sampler.stats())
                if sampler.spatial_mask is not None:
                    row.update(sampler.spatial_mask.stats())
            writer.writerow(row)
            log.flush()
            print(f"Epoch {epoch:03d} | loss {loss:.4f} | "
                  f"val clean {metrics['clean_acc']:.2%} | FGSM {metrics['fgsm_robust_acc']:.2%} | "
                  f"PGD {metrics['pgd_robust_acc']:.2%}", flush=True)
            state = {
                "task": "cifar10-classification", "model": model.state_dict(),
                "settings": settings, "val_metrics": metrics, "epoch": epoch,
            }
            # 只用验证集 PGD 鲁棒准确率选模，测试集留给最终报告。
            if metrics["pgd_robust_acc"] > best:
                best = metrics["pgd_robust_acc"]
                save_checkpoint(state, args.output / "best.pt")
            save_checkpoint(state, args.output / "last.pt")


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, default=Path("data"))
    common.add_argument("--download", action="store_true", help="缺少官方 CIFAR-10 时下载")
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--batch-size", type=int, default=64)
    common.add_argument("--workers", type=int, default=0)
    common.add_argument("--seed", type=int, default=3407)
    common.add_argument("--eps", type=float, default=4, help="L∞ 预算，以 1/255 为单位")

    evaluation = argparse.ArgumentParser(add_help=False)
    evaluation.add_argument("--pgd-alpha", type=float, default=2, help="PGD 步长，以 1/255 为单位")
    evaluation.add_argument("--eval-pgd-steps", type=int, default=20)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", parents=[common, evaluation])
    train_parser.add_argument("--method", choices=("clean", "pgd", "pfd", *MIXED_METHODS), required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--distribution", type=Path)
    train_parser.add_argument("--pfd-variant", choices=PFD_VARIANTS, help="PFD 分布采样消融组")
    train_parser.add_argument("--cam-checkpoint", type=Path, help="sparse 组的干净分类模型")
    train_parser.add_argument("--basnet-weights", type=Path, help="sparse 组的 BASNet 完整权重")
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--lr", type=float, default=2e-4)
    train_parser.add_argument("--split-seed", type=int, default=3407)
    train_parser.add_argument("--val-size", type=int, default=5000)
    train_parser.add_argument("--train-pgd-steps", type=int, default=10)

    fit_parser = commands.add_parser("fit-distribution", parents=[common])
    fit_parser.add_argument("--checkpoint", type=Path, required=True)
    fit_parser.add_argument("--samples", type=int, default=1000)
    fit_parser.add_argument("--output", type=Path, required=True)

    test_parser = commands.add_parser("evaluate", parents=[common, evaluation])
    test_parser.add_argument("--checkpoint", type=Path, required=True)
    test_parser.add_argument("--autoattack", action="store_true",
                             help="在官方测试集额外评估 AutoAttack standard")
    test_parser.add_argument("--ignore-extra-class-dirs", action="store_true",
                             help="目录版测试集仅读取 CIFAR-10 的十个类别目录")
    audit_parser = commands.add_parser("audit-data", help="核查各类样本数和被排除的测试目录")
    audit_parser.add_argument("--data-root", type=Path, default=Path("data"))
    audit_parser.set_defaults(ignore_extra_class_dirs=True, download=False)

    args = parser.parse_args()
    if args.command == "audit-data":
        return args
    if args.batch_size < 1 or args.workers < 0 or not 0 < args.eps <= 255:
        parser.error("要求 batch-size ≥ 1、workers ≥ 0、0 < eps ≤ 255")
    if args.command in ("train", "evaluate") and (
        not 0 < args.pgd_alpha <= 255 or args.eval_pgd_steps < 1
    ):
        parser.error("要求 0 < pgd-alpha ≤ 255、eval-pgd-steps ≥ 1")
    if args.command == "train":
        if args.epochs < 1 or args.train_pgd_steps < 1 or not args.lr > 0:
            parser.error("要求 epochs ≥ 1、train-pgd-steps ≥ 1、lr > 0")
        if args.method in PFD_METHODS and args.distribution is None:
            parser.error(f"{args.method} 需要 --distribution，先执行 fit-distribution")
        if args.pfd_variant and args.method not in PFD_METHODS:
            parser.error("--pfd-variant 仅适用于 pfd 或 pgd-pfd")
        if args.pfd_variant == "sparse":
            if args.cam_checkpoint is None or args.basnet_weights is None:
                parser.error("sparse 需要 --cam-checkpoint 和 --basnet-weights")
        elif args.cam_checkpoint is not None or args.basnet_weights is not None:
            parser.error("掩膜模型参数仅适用于 --pfd-variant sparse")
    return args


def main():
    args = parse_args()
    if args.command == "audit-data":
        audit_data(args)
        return
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.command == "train":
        train(args, device)
    elif args.command == "fit-distribution":
        fit_distribution(args, device)
    else:
        model, state = load_classifier(args.checkpoint, device)
        test_data = cifar10(args, train=False)
        print(f"CIFAR-10 测试样本数：{len(test_data)}", flush=True)
        metrics = evaluate(model, make_loader(test_data, args), args, device,
                           autoattack=args.autoattack)
        method = state["settings"]["method"]
        if method in PFD_METHODS:
            method += "/" + (state["settings"].get("pfd_variant") or "original")
        print(f"CIFAR-10 test | {method} | epoch {state['epoch']} | "
              f"L∞ {args.eps:g}/255 | PGD {args.eval_pgd_steps} steps, alpha {args.pgd_alpha:g}/255")
        for name, value in metrics.items():
            print(f"{name}: {value:.2%}")


if __name__ == "__main__":
    main()
