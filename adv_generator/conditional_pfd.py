"""按类别和混淆向量选择参考扰动，生成 A1–C2 六种配对候选。"""

import math

import torch
from torch.nn import functional as F


def balanced_indices(targets, train_indices, per_class, seed):
    """只从训练子集抽取参考样本，与验证图像严格分离。"""
    pool = torch.as_tensor(train_indices)
    labels = torch.as_tensor(targets)[pool]
    rng = torch.Generator().manual_seed(seed)
    selected = []
    for label in range(10):
        group = pool[labels == label]
        if len(group) < per_class:
            raise ValueError(f"训练子集类别 {label} 只有 {len(group)} 张，无法抽取 {per_class} 张")
        selected.extend(group[torch.randperm(len(group), generator=rng)[:per_class]].tolist())
    return selected


def confusion_vectors(logits, labels, temperature):
    # 保留十个类别的位置，把真实类的概率置零，其余九项重新归一化。
    # Xception 使用余弦分类头，分数可能很接近。用双精度排序，避免相似度被舍入成 1。
    scores = logits.double() / temperature
    scores.scatter_(1, labels[:, None], -torch.inf)
    return F.normalize(scores.softmax(dim=1), dim=1)


def select_neighbors(similarity, labels, bank_labels, k, generator):
    """不放回取 K 个索引。A 和 B 使用同一随机顺序，B 仅在同类别内取样。"""
    same = labels[:, None].eq(bank_labels[None, :])
    if same.sum(1).min().item() < k:
        raise ValueError("每个类别的可用参考数必须至少为 K")
    order = torch.rand(similarity.shape, generator=generator, device=similarity.device)
    return {
        "A": order.topk(k, dim=1).indices,
        "B": order.masked_fill(~same, -torch.inf).topk(k, dim=1).indices,
        "C": similarity.masked_fill(~same, -torch.inf).topk(k, dim=1).indices,
    }


def local_sample(deltas, coefficients, scale):
    """deltas 为 [批大小, K, 通道, 高, 宽]，每个参考扰动共享一个高斯系数。"""
    mean = deltas.mean(dim=1)
    centered = deltas - mean[:, None]
    # 对应经验协方差除以 K。沿参考维度加权，无需显式构造 3072×3072 协方差。
    residual = (centered * coefficients[:, :, None, None, None]).sum(dim=1)
    return mean + (scale / math.sqrt(deltas.size(1))) * residual


@torch.no_grad()
def conditional_candidates(images, bank, neighbors, eps, scale, generator):
    """每张图每组只生成一个候选，所有组都不查看评估模型的损失。"""
    n, k = neighbors["A"].shape
    row = torch.arange(n, device=images.device)
    # 三种选择策略共用随机位置和高斯系数，1 与 2 共用完全相同的参考集合。
    pick = torch.randint(k, (n,), device=images.device, generator=generator)
    coef = torch.randn(n, k, device=images.device, generator=generator)
    result = {}
    for prefix, indices in neighbors.items():
        deltas = bank[indices]
        direct = deltas[row, pick]
        sampled = local_sample(deltas, coef, scale)
        for suffix, delta in (("1", direct), ("2", sampled)):
            # 全程保留正负号。先限制 L∞，再裁剪到合法像素区间。
            result[prefix + suffix] = (images + delta.clamp(-eps, eps)).clamp(0, 1)
    return result
