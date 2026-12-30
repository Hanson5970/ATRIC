"""在同一批原图上先做 B，再做 A。此模块不构建优化器，也没有测试集入口。"""

from types import SimpleNamespace

import torch
from torch.nn import functional as F

from adv_generator.v2_init import pair_coins, uniform_start
from adv_generator.v2_regions import (
    Trajectory, evaluation, local_metrics, partitions, pgd_path, require_rows, rms255, valid_pixels,
)


@torch.no_grad()
def clean_predictions(model, batches, device):
    """原图前向只依赖检查点和图像，在不同采样种子之间共享。"""
    outputs = []
    with evaluation(model):
        for images, labels, indices in batches:
            x, y = images.to(device), labels.to(device)
            logits = model(x)
            ce = F.cross_entropy(logits, y, reduction="none")
            require_rows(valid_pixels(x, x, 0) & torch.isfinite(logits).all(1)
                         & torch.isfinite(ce), indices, "原图或模型输出非法")
            outputs.append((logits.argmax(1).eq(y).cpu(), ce.cpu()))
    return outputs


def check_baseline(model, batch, device, attack, seed):
    """仅在接口检查中运行。小批次在同一设备重置噪声流，与旧 PGD 做逐像素对照。"""
    from robust_cifar10 import pgd
    images, labels, indices = (v[:8] for v in batch)
    x, y = images.to(device), labels.to(device)
    args = SimpleNamespace(eps=attack["eps_255"], pgd_alpha=attack["alpha_255"])
    params = dict(eps=args.eps / 255, alpha=args.pgd_alpha / 255, steps=attack["steps"])
    old = pgd(model, args, params["steps"])
    with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
        torch.manual_seed(seed)
        baseline = old(x, y)
        torch.manual_seed(seed)
        start = torch.empty_like(x).uniform_(-params["eps"], params["eps"])
    plain, _ = pgd_path(model, x, y, start, indices, **params)
    watched, _ = pgd_path(model, x, y, start, indices, observer=Trajectory(), **params)
    errors = (baseline - plain).abs().flatten(1).amax(1)
    observer_errors = (plain - watched).abs().flatten(1).amax(1)
    require_rows((errors <= 1e-6) & (observer_errors == 0), indices,
                 "原 PGD、共享 PGD 或开关轨迹记录器的终点不一致")
    return dict(indices=indices.tolist(), baseline_max_abs=float(errors.max()),
                observer_max_abs=float(observer_errors.max()))


def evaluate_batch(model, batch, clean, bank, device, seed, plan):
    images, labels, indices = batch
    x, y = images.to(device), labels.to(device)
    ids = indices.tolist()
    cfg = plan["attack"]
    eps, alpha = cfg["eps_255"] / 255, cfg["alpha_255"] / 255
    record = plan["initialization"]["steps_to_record"]
    result = dict(index=indices, label=labels, clean_ok=clean[0], clean_ce=clean[1])

    def run(method, start, observer=None):
        final, history = pgd_path(model, x, y, start, indices, eps=eps, alpha=alpha,
                                  steps=cfg["steps"], record=record, observer=observer)
        # 每项 [N,5] 的列依次对应 0、1、3、5、10 步。起点裁剪前强度单独保留。
        result[method] = {k: torch.stack([history[t][k] for t in record], dim=1)
                          for k in history[0]}
        result[method]["raw_rms_255"] = rms255(start)
        return final

    # B 共用 I0，三组分区从同一个终点构造。A 的 I0 直接读取这条路径的完整图统计。
    trajectory = Trajectory()
    full = run("I0", uniform_start(x, ids, seed, eps), trajectory)
    split = len(plan["spatial"]["update_indices_zero_based"]["early"])
    curve, dynamic, fallback = trajectory.scores(split)
    coins = pair_coins(ids, seed, device)
    masks, energy, pairs = partitions(full - x, trajectory.static, dynamic, fallback, coins)
    require_rows(torch.isfinite(curve.flatten(1)).all(1) & torch.isfinite(dynamic).all(1)
                 & torch.isfinite(trajectory.static).all(1), indices, "显著性含非有限值")
    result["trace"] = dict(contributions=curve, static=trajectory.static, dynamic=dynamic,
                           energy=energy, pairs=pairs, coins=coins, fallback=fallback)
    for name, blocks in masks.items():
        result[name] = local_metrics(model, x, y, full, blocks, indices, eps)
        result[name]["fallback"] = fallback if name == "S3" else torch.zeros_like(fallback)

    # A 固定 S0，只在训练生成池抽一次同类索引。PGD 梯度始终来自本次被测的模型。
    starts, refs = bank.starts(labels, ids, seed, device)
    result["ref_ids"] = refs
    require_rows((refs != indices[:, None]).all(1) &
                 (refs.sort(1).values.diff(dim=1) > 0).all(1), indices, "参考索引含自身或重复")
    for name, start in starts.items():
        run(name, start)
    return result


def flatten_tensors(data, prefix=""):
    """将两层字典的每个张量按路径命名，逐项检查重放结果。"""
    for name, value in data.items():
        if isinstance(value, dict):
            yield from flatten_tensors(value, prefix + name + "/")
        else:
            yield prefix + name, value


def evaluate_seed(model, batches, clean, bank, device, seed, plan, replay=None):
    """分批搬回 CPU。接口复跑时比较所有标志、损失、抽样索引、分区和轨迹。"""
    parts = {}
    start = 0
    for batch, preds in zip(batches, clean):
        current = evaluate_batch(model, batch, preds, bank, device, seed, plan)
        indices = batch[2]
        for key, tensor in flatten_tensors(current):
            cpu = tensor.detach().cpu()
            if replay is not None:
                expected = replay
                for item in key.split("/"):
                    expected = expected[item]
                equal = (cpu == expected[start:start + len(cpu)]).reshape(len(cpu), -1).all(1)
                require_rows(equal, indices, "固定输入重放不一致 " + key)
            else:
                parts.setdefault(key, []).append(cpu)
        start += len(indices)
        del current
    if start != sum(len(b[2]) for b in batches):
        raise ValueError("验证图与原图预测数不一致")
    if replay is not None:
        return
    data = {}
    for key, tensors in parts.items():
        target = data
        names = key.split("/")
        for item in names[:-1]:
            target = target.setdefault(item, {})
        target[names[-1]] = torch.cat(tensors)
    return data
