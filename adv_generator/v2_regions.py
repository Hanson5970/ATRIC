"""V2 冻结诊断。共享 PGD 路径和 B 的互补分区，全部计算使用 [0,1] 像素。"""

from contextlib import contextmanager

import torch
from torch.nn import functional as F


class SampleError(ValueError):
    """保存原数据集索引，避免用批内位置追查错误。"""

    def __init__(self, message, indices):
        self.indices = list(indices)
        super().__init__(f"{message}，原索引 {self.indices}")


def require_rows(ok, indices, message):
    """每行对应一张图。将检查合并到批末，减少逐步读回 GPU 的等待。"""
    flags = ok.detach().cpu()
    if not flags.all():
        ids = torch.as_tensor(indices, device="cpu")
        raise SampleError(message, ids[~flags].tolist())


@contextmanager
def evaluation(model):
    # 原模型可能只冻结了部分 BN。精确恢复各子模块原有的 train/eval 标志。
    states = [(layer, layer.training) for layer in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for layer, training in states:
            layer.training = training


def rms255(delta):
    """逐图跨所有通道和空间位置求 RMS，随后换回 0–255 单位。"""
    return delta.flatten(1).square().mean(1).sqrt() * 255


def valid_pixels(x, z, eps):
    pixels = z.flatten(1)
    return (torch.isfinite(pixels).all(1) & (pixels.amin(1) >= 0) & (pixels.amax(1) <= 1)
            & ((z - x).flatten(1).abs().amax(1) <= eps + 1e-6))


@torch.no_grad()
def pgd_path(model, x, y, start, indices, *, eps, alpha, steps, record=(), observer=None):
    """start 是裁剪前的有符号扰动。第 0 步是投影后的起点，绝不把原图算入轨迹。

    返回最终图和指定步骤的逐图统计。中间步直接复用求梯度时的 logits，
    只在要求记录终点时多做一次前向。observer(t, g, dz) 不持有计算图。
    """
    if x.shape != start.shape or steps < 1 or not (0 < eps <= 1 and 0 < alpha <= 1):
        raise ValueError("起点形状或 PGD 参数不合法")
    if tuple(sorted(set(record))) != tuple(record) or any(t < 0 or t > steps for t in record):
        raise ValueError("记录步必须严格递增且位于 0 至总步数之间")
    x = x.detach()
    z = (x + start.clamp(-eps, eps)).clamp(0, 1)
    valid = valid_pixels(x, x, eps) & torch.isfinite(start.flatten(1)).all(1)
    history = {}
    with evaluation(model):
        for t in range(steps + 1):
            valid &= valid_pixels(x, z, eps)
            if t == steps and t not in record:
                break
            if t < steps:
                with torch.enable_grad():
                    leaf = z.detach().requires_grad_(True)
                    logits = model(leaf)
                    # 和原 torchattacks.PGD 一样使用平均 CE 求导，只计算输入梯度。
                    grad, = torch.autograd.grad(F.cross_entropy(logits, y), leaf)
                logits = logits.detach()
                valid &= torch.isfinite(grad.flatten(1)).all(1)
            else:
                logits = model(z)
            valid &= torch.isfinite(logits).all(1)
            if t in record:
                d = z - x
                amplitude = d.flatten(1).abs()
                ce = F.cross_entropy(logits, y, reduction="none")
                valid &= torch.isfinite(ce)
                history[t] = dict(ce=ce, ok=logits.argmax(1).eq(y), rms_255=rms255(d),
                                  linf_255=amplitude.amax(1),
                                  saturation=(amplitude >= eps - 1e-6).float().mean(1))
            if t == steps:
                break
            # 与旧版保持相同的浮点运算顺序，先投影 L∞ 球，再截取合法像素。
            candidate = z + alpha * grad.sign()
            following = (x + (candidate - x).clamp(-eps, eps)).clamp(0, 1)
            if observer is not None:
                # eval 下各图独立，乘批大小还原逐图 CE 梯度，尾批尺度也一致。
                observer(t, grad * len(x), following - z)
            z = following.detach()
    require_rows(valid, indices, "PGD 出现非有限值、越界像素或超预算")
    return z, history


def block_sum(values):
    """[N,C,32,32] -> [N,16]，按行优先编号，三个通道共用 8×8 空间块。"""
    n, c, h, w = values.shape
    if (h, w) != (32, 32):
        raise ValueError("当前方案要求 32×32 输入")
    return values.reshape(n, c, 4, 8, 4, 8).sum((1, 3, 5)).reshape(n, 16)


class Trajectory:
    """每步只留 16 个块贡献，显存不随迭代保留整图梯度和位移。"""

    def __init__(self):
        self.static = None
        self.contributions = []

    @torch.no_grad()
    def __call__(self, t, grad, displacement):
        if t != len(self.contributions):
            raise ValueError("轨迹步序不连续")
        if t == 0:
            self.static = block_sum(grad.abs())
        # 正部在逐元素乘积上计算。饱和且未移动的元素贡献严格为零。
        self.contributions.append(block_sum((grad * displacement).relu()))

    def scores(self, split=5):
        if not 0 < split < len(self.contributions):
            raise ValueError("早期和后期窗口都必须非空")
        curve = torch.stack(self.contributions, dim=1)  # [N,T,16]
        early, late = curve[:, :split].sum(1), curve[:, split:].sum(1)
        a, b = early.sum(1, keepdim=True), late.sum(1, keepdim=True)
        # 避免 0/0，不能对接近零的正数窗口任意加常数改变空间份额。
        score = late / b.masked_fill(b == 0, 1) - early / a.masked_fill(a == 0, 1)
        fallback = (a[:, 0] == 0) | (b[:, 0] == 0) | (score.amax(1) == score.amin(1))
        return curve, score, fallback


def partitions(delta, static, dynamic, fallback, coins):
    """S1–S3 共用 8 对块和逐对硬币。返回 [N,16] 布尔掩膜及能量和配对。"""
    energy = block_sum(delta.square())
    # 稳定排序保证能量相同时按原块编号排列，不给能量人为加微小扰动。
    pairs = energy.argsort(dim=1, stable=True).reshape(len(delta), 8, 2)
    first, second = pairs.unbind(2)

    def select(score):
        if score is None:
            pick_first = coins
        else:
            left, right = score.gather(1, first), score.gather(1, second)
            pick_first = torch.where(left == right, coins, left > right)
        chosen = torch.where(pick_first, first, second)
        return torch.zeros_like(energy, dtype=torch.bool).scatter_(1, chosen, True)

    random_mask = select(None)
    masks = {"S1": random_mask, "S2": select(static),
             "S3": torch.where(fallback[:, None], random_mask, select(dynamic))}
    return masks, energy, pairs


def local_views(x, full, blocks):
    """掩膜只作用于最终扰动。直接选取原图或终点的像素，不引入二次舍入。"""
    mask = blocks.reshape(-1, 1, 4, 4).repeat_interleave(8, 2).repeat_interleave(8, 3)
    return torch.where(mask, full, x), torch.where(mask, x, full)


@torch.no_grad()
def local_metrics(model, x, y, full, blocks, indices, eps):
    """覆盖全部查询图。两侧分别前向，峰值批量保持为 N，未放大局部扰动。"""
    a, b = local_views(x, full, blocks)
    da, db, d = a - x, b - x, full - x
    ea, eb, total = (v.flatten(1).square().sum(1) for v in (da, db, d))
    valid = (valid_pixels(x, a, eps) & valid_pixels(x, b, eps) & (blocks.sum(1) == 8)
             & ((da + db - d).flatten(1).abs().amax(1) <= 1e-6)
             & torch.isclose(ea + eb, total, atol=1e-8, rtol=1e-5))
    with evaluation(model):
        la, lb = model(a), model(b)
    ce_a, ce_b = (F.cross_entropy(t, y, reduction="none") for t in (la, lb))
    valid &= torch.isfinite(la).all(1) & torch.isfinite(lb).all(1)
    valid &= torch.isfinite(ce_a) & torch.isfinite(ce_b)
    require_rows(valid, indices, "局部像素、面积、扰动重组、能量守恒或输出有限性检查失败")
    return dict(ok_a=la.argmax(1).eq(y), ok_b=lb.argmax(1).eq(y), ce_a=ce_a, ce_b=ce_b,
                rms_a_255=rms255(da), rms_b_255=rms255(db), energy_a=ea, energy_b=eb,
                mask=blocks)
