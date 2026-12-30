"""V2 初始化。只在训练子集建库，按原图索引绑定各随机流，首轮只比较 I0/I2/I3。"""

import math
import torch
from torch.nn import functional as F

from .conditional_pfd import balanced_indices
from .v2_regions import evaluation, require_rows, valid_pixels


# 在 50,000 个原索引及给定的连续采样种子下，各流的种子互不重合。
# 统一在 CPU 产生，改变批次顺序、批大小或是否启用局部分支不会改变抽样。
STREAMS = {"uniform": 1, "coin": 2, "reference": 3, "u": 4, "v": 5, "calibration": 6}


def stream(seed, index, name):
    value = (int(seed) * 1000003 + int(index) * 11 + STREAMS[name]) % (2 ** 32)
    return torch.Generator().manual_seed(value)


def uniform_start(x, indices, seed, eps):
    """I0 独立均匀噪声，合法像素投影由共享 PGD 完成。"""
    return torch.stack([torch.empty(x.shape[1:], dtype=x.dtype).uniform_(
        -eps, eps, generator=stream(seed, i, "uniform")) for i in indices]).to(x.device)


def pair_coins(indices, seed, device):
    return torch.stack([torch.rand(8, generator=stream(seed, i, "coin")) < 0.5
                        for i in indices]).to(device)


def reference_ids(targets, train, val, spec):
    """按类取固定顺序的原始索引，前 64 个供生成，后 36 个仅供校准。"""
    n = spec["per_class"]
    if n != spec["generation_per_class"] + spec["calibration_per_class"]:
        raise ValueError("参考池与校准池大小之和不符")
    ids = balanced_indices(targets, train, n, spec["seed"])
    if len(set(ids)) != 10 * n or set(ids) & set(val) or not set(ids).issubset(train):
        raise ValueError("参考库存在重复、越界或验证泄漏")
    ids = torch.tensor(ids).reshape(10, n)
    if not (torch.as_tensor(targets)[ids] == torch.arange(10)[:, None]).all():
        raise ValueError("参考索引的类别顺序不正确")
    return ids


def fgsm_deltas(model, loader, device, eps, ids):
    """用冻结的全批 PGD 教师生成一次 FGSM，返回真实有符号差值 [10,100,C,H,W]。"""
    batches, order, labels = [], [], []
    with evaluation(model), torch.enable_grad():
        for images, target, indices in loader:
            x = images.to(device).detach().requires_grad_(True)
            logits = model(x)
            loss = F.cross_entropy(logits, target.to(device))
            grad, = torch.autograd.grad(loss, x)
            # 不额外计算混淆向量。0、1 边界处的实际位移可能小于预算。
            x = x.detach()
            z = (x + eps * grad.sign()).clamp(0, 1)
            valid = (valid_pixels(x, x, eps) & valid_pixels(x, z, eps)
                     & torch.isfinite(grad.flatten(1)).all(1) & torch.isfinite(logits).all(1))
            require_rows(valid, indices, "FGSM 参考图、梯度、输出或预算异常")
            batches.append((z - x).cpu())
            order.append(indices)
            labels.append(target)
    if not torch.equal(torch.cat(order), ids.flatten()):
        raise ValueError("参考图加载顺序与原始索引不一致或丢失尾批")
    require_rows(torch.cat(labels).reshape_as(ids).eq(torch.arange(10)[:, None]).flatten(),
                 ids.flatten(), "参考图标签与预期不一致")
    return torch.cat(batches).reshape(*ids.shape, *batches[0].shape[1:])


def offdiag_inner(a, b):
    """中心化残差 [重复次数,K,D] 的非对角协方差内积，每次只生成 K×K 小矩阵。"""
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("两组残差形状应同为 [重复次数,K,D]")
    a, b = a.double(), b.double()
    k = a.shape[1]
    full = torch.bmm(a, b.transpose(1, 2)).square().sum((1, 2)) / (k * k)
    diag = (a.square().mean(1) * b.square().mean(1)).sum(1)
    # 仅消除相减引起的舍入误差。跨组的真实内积可以为负，须保留到汇总。
    tol = 64 * torch.finfo(torch.float64).eps * (full + diag)
    return (full - diag).masked_fill((full - diag).abs() <= tol, 0)


def optimal_rho(cross, self_a, self_b):
    """先汇总各次对称预测误差的内积，再求一次裁剪解，零分母约定取 0。"""
    denominator = (self_a.clamp_min(0) + self_b.clamp_min(0)).double().sum()
    if denominator == 0:
        return 0.
    return float((2 * cross.double().sum() / denominator).clamp(0, 1))


def calibration_draws(pool_ids, label, settings, exclude=None):
    """返回 [重复次数,2,K] 池内行号。每次先排除查询，再对剩余行做一次无放回排列。"""
    valid = torch.arange(len(pool_ids))
    if exclude is not None:
        valid = valid[pool_ids != exclude]
    k = settings["block_size"]
    if len(valid) < 2 * k:
        raise ValueError("排除自身后校准池不足两组")
    rng = stream(settings["split_seed"], label, "calibration")
    return torch.stack([valid[torch.randperm(len(valid), generator=rng)[:2 * k]].reshape(2, k)
                        for _ in range(settings["repetitions"])])


def calibration_rho(pool, draws):
    # [重复次数,2,K,C,H,W] 展平为 [重复次数,2,K,D]，中心化和累加均用双精度。
    groups = pool[draws].double().flatten(3)
    a, b = (groups - groups.mean(2, keepdim=True)).unbind(1)
    return optimal_rho(offdiag_inner(a, b), offdiag_inner(a, a), offdiag_inner(b, b))


def gaussian_parts(refs, u, v):
    """refs=[N,K,...]，u=[N,K] 和 v=[N,...] 是相互独立的标准高斯噪声。

    输出均值、独立残差 σ⊙v、相关残差 Rᵀu/√K。总体方差除 K，不用 K−1。
    """
    n, k = refs.shape[:2]
    if k < 2 or u.shape != (n, k) or v.shape != (n, *refs.shape[2:]):
        raise ValueError("高斯采样的 K 或噪声形状无效")
    mean = refs.mean(1)
    residual = refs - mean[:, None]
    sigma = residual.square().mean(1).sqrt()
    weights = u.reshape(n, k, *([1] * (refs.ndim - 2)))
    shared = (residual * weights).sum(1) / math.sqrt(k)
    return mean, sigma * v, shared


def shrink_sample(parts, rho):
    """校验中间收缩值时复用同一对独立噪声；仅在裁剪前保证边际分布不变。"""
    mean, independent, shared = parts
    r = torch.as_tensor(rho, dtype=mean.dtype, device=mean.device)
    if not ((r >= 0) & (r <= 1)).all():
        raise ValueError("相关性保留系数必须在 [0,1]")
    r = r.reshape(-1, *([1] * (mean.ndim - 1)))
    return mean + r.sqrt() * shared + (1 - r).sqrt() * independent


class ReferenceBank:
    """CPU 持有固定参考库和校准结果。对验证集只需计算十个系数。"""

    def __init__(self, ids, deltas, settings):
        spec = settings["bank"]
        if ids.shape != (10, spec["per_class"]) or ids.shape != deltas.shape[:2]:
            raise ValueError("类别参考池形状不一致")
        if ids.unique().numel() != ids.numel() or not torch.isfinite(deltas).all():
            raise ValueError("参考池含重复索引或非有限扰动")
        self.k = settings["k"]
        g = spec["generation_per_class"]
        self.ids, self.deltas = ids[:, :g], deltas[:, :g]
        self.cal_ids, self.cal_deltas = ids[:, g:], deltas[:, g:]
        self.calibration = settings["calibration"]
        self.cache = {}

    def rho(self, label, query=None):
        pool_ids = self.cal_ids[label]
        exclude = int(query) if query is not None and (pool_ids == query).any() else None
        key = (label, exclude)
        if key not in self.cache:
            draws = calibration_draws(pool_ids, label, self.calibration, exclude)
            self.cache[key] = calibration_rho(self.cal_deltas[label], draws)
        return self.cache[key]

    def sample_rows(self, labels, indices, seed):
        """先排除自身再不放回采样。返回 [N,K] 行号，不是原数据集索引。"""
        rows = []
        for label, idx in zip(labels.tolist(), indices):
            choices = torch.where(self.ids[label] != idx)[0]
            if len(choices) < self.k:
                raise ValueError("生成池排除自身后不足 K 个参考")
            order = torch.randperm(len(choices), generator=stream(seed, idx, "reference"))
            rows.append(choices[order[:self.k]])
        return torch.stack(rows)

    @torch.no_grad()
    def starts(self, labels, indices, seed, device):
        """一次抽取共享参考和均值，返回两种原始起点及用于复核的原索引。"""
        labels = labels.cpu()
        rows = self.sample_rows(labels, indices, seed)
        ref_ids = self.ids[labels[:, None], rows]
        refs = self.deltas[labels[:, None], rows]
        u = torch.stack([torch.randn(self.k, generator=stream(seed, i, "u")) for i in indices])
        v = torch.stack([torch.randn(refs.shape[2:], generator=stream(seed, i, "v"))
                         for i in indices])
        mean, independent, shared = gaussian_parts(refs, u, v)
        return {"I2": (mean + independent).to(device), "I3": (mean + shared).to(device)}, ref_ids
