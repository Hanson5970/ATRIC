"""V2 冻结记录的补充复核。仅需 Python 3.8+ 与 NumPy，不加载模型或图像。

在理论复审稿 review_v2.py 的配对逻辑上扩展。输入目录保持只读，
默认在其同级的 reviews/ 下创建唯一目录及仅含汇总的 ZIP。
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

SEEDS = tuple(range(3407, 3412))
STARTS = ("I0", "I2", "I3")
REGIONS = ("S1", "S2", "S3")
CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
FLAGS = {"True": True, "False": False, "1": True, "0": False}
EXPECTED = {"probe": 2850, "teacher": 2953}
N = 5000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def metadata(folder, notes):
    """以冻结运行保存的清单为准。没有清单时保留可计算的统计，显式标记缺项。"""

    def read(name):
        path = folder / name
        if not path.is_file():
            notes.append("缺少 " + name + "，无法核对该文件。")
            return None
        return json.loads(path.read_text(encoding="utf-8-sig"))

    checks, manifest = read("checks.json"), read("manifest.json")
    if checks is not None:
        require(
            checks["phase"] == "frozen"
            and checks["status"] == "passed"
            and checks["limit"] == N
            and tuple(checks["seeds"]) == SEEDS
            and not checks.get("failed_indices"),
            "冻结检查未通过或实验配置不符",
        )
        done = checks["completed"]
        require(
            len(done) == 10
            and {(r["model"], r["seed"]) for r in done} == {(m, s) for m in EXPECTED for s in SEEDS},
            "五种子双模型运行不完整",
        )
        for r in done:
            require(
                r["n"] == N
                and r["clean_correct"] == EXPECTED[r["model"]]
                and all(
                    r[k] is True
                    for k in ("finite", "budget", "complementary", "energy_conserved", "model_unchanged")
                ),
                "冻结检查中的样本量、预算或模型检查异常",
            )
    if manifest is None:
        notes.append("ρ 和类别相关性不可估计。")
        return {}, [None] * 10
    d, bank = manifest["dataset"], manifest["bank"]
    require(
        d["classes"] == CLASSES and len(d["query_indices"]) == N and d["query_indices"] == d["val_indices"],
        "类别或验证集不符",
    )
    cfg = manifest["plan"]
    a = cfg["attack"]
    require(
        cfg["dataset"]["split_seed"] == 3407
        and cfg["phases"]["frozen"]["split"] == "val"
        and (a["steps"], a["eps_255"], a["alpha_255"]) == (10, 4, 2),
        "划分或攻击设置不符",
    )
    rho = bank["rho_by_class"]
    require(len(rho) == 10 and all(0 <= v <= 1 for v in rho), "类别校准系数异常")
    generation, calibration = bank["generation"], bank["calibration"]
    ids = [i for pool in generation + calibration for i in pool]
    require(
        len(generation) == len(calibration) == 10
        and all(len(p) == 64 for p in generation)
        and all(len(p) == 36 for p in calibration)
        and len(set(ids)) == 1000
        and set(ids).isdisjoint(d["val_indices"]),
        "参考池重复、大小不符或含验证图",
    )
    return manifest, rho


def load_samples(path, manifest):
    """用模型、种子、原图索引、方法作为联合键，允许任意行顺序。"""
    pools = {m: {} for m in EXPECTED}
    bank = [set(group) for group in manifest["bank"]["generation"]] if manifest else None
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        fields = {
            "model",
            "seed",
            "index",
            "method",
            "label",
            "clean_ok",
            "clean_ce",
            "full_ok",
            "ok_t10",
            "ce_t10",
            "ok_a",
            "ok_b",
            "ce_a",
            "ce_b",
        }
        require(fields.issubset(reader.fieldnames or []), "paired_samples.csv 缺列")
        for r in reader:
            try:
                m, seed, i, name = r["model"], int(r["seed"]), int(r["index"]), r["method"]
                require(m in pools and seed in SEEDS and name in STARTS + REGIONS, "模型、种子或方法不符")
                row = pools[m].setdefault((seed, i), {})
                require(name not in row, "重复逐图记录")
                c, ok, loss = int(r["label"]), FLAGS[r["clean_ok"]], float(r["clean_ce"])
                require(0 <= c < 10 and 0 <= i < 50000, "类别或原图索引越界")
                require(row.setdefault("clean", (c, ok, loss)) == (c, ok, loss), "同图原始信息不一致")
                full, ce = FLAGS[r["full_ok"]], float(r["ce_t10"])
                require(full == FLAGS[r["ok_t10"]], "第 10 步的正确标志不符")
                values = (full, ce)
                if name in REGIONS:
                    values += (FLAGS[r["ok_a"]], FLAGS[r["ok_b"]], float(r["ce_a"]), float(r["ce_b"]))
                elif name in ("I2", "I3") and "ref_indices" in r:
                    refs = tuple(map(int, r["ref_indices"].split()))
                    require(
                        len(refs) == len(set(refs)) == 16
                        and i not in refs
                        and (bank is None or bank[c].issuperset(refs))
                        and row.setdefault("refs", refs) == refs,
                        "同类参考、自身排除或共享索引异常",
                    )
                require(
                    math.isfinite(loss) and loss >= 0 and all(math.isfinite(x) and x >= 0 for x in values),
                    "存在非法损失值",
                )
                row[name] = values
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"逐图表第 {reader.line_num} 行异常，{exc}") from exc
    return pools


def arrays(pool):
    """对齐后的数组为 [5, N, 字段]。S 的前两列必须逐图复现 I0 的标志和 CE。"""
    ids = sorted({i for s, i in pool})
    keys = ("clean",) + STARTS + REGIONS
    require(
        len(ids)
        and len(pool) == len(ids) * len(SEEDS)
        and all(set(keys).issubset(row) for row in pool.values()),
        "种子或六组记录不完整",
    )
    table = {k: np.array([[pool[s, i][k] for i in ids] for s in SEEDS], dtype=np.float64) for k in keys}
    require(np.all(table["clean"] == table["clean"][0]), "不同种子干净预测不一致")
    for name in REGIONS:
        require(np.array_equal(table[name][:, :, :2], table["I0"]), "S 组没有共享 I0 终点")
    return ids, table


def avg(x):
    # 空集合保留 NA，不能将“未观察到样本”记成“零错误”。
    return float(np.mean(x)) if len(x) else None


def pct(a, b):
    return 100.0 * a / b if b else None


def summary(rows, keys):
    """在种子或种子对内先求指标，再对有效行等权平均，不对这些行作独立推断。"""
    return {key: avg([r[key] for r in rows if r[key] is not None]) for key in keys}


def direction(values):
    return "".join("+" if v > 0 else "-" if v < 0 else "0" for v in values)


def init_checks(model, t, rho, out):
    """A1 在原图正确集比较两个端点。按类最优先跨种子平均再选，禁止逐图选优。"""
    labels = t["clean"][0, :, 0].astype(int)
    clean = t["clean"][0, :, 1].astype(bool)
    n = int(clean.sum())
    bad = {m: clean[None, :] & (t[m][:, :, 0] == 0) for m in STARTS}
    ce = t["I3"][:, :, 1] - t["I2"][:, :, 1]
    best_by_class = 0
    for c in [*range(10), "ALL"]:
        sel = clean if c == "ALL" else clean & (labels == c)
        k = int(sel.sum())
        base = dict(
            model=model,
            class_id=c,
            name="ALL" if c == "ALL" else CLASSES[c],
            rho=None if c == "ALL" else rho[c],
            clean_n=k,
        )
        a, b = (bad[m][:, sel].sum(axis=1) for m in ("I2", "I3"))
        diffs = [avg(row[sel]) for row in ce]
        for j, s in enumerate(SEEDS):
            out["A1_seeds"].append(
                dict(
                    **base,
                    seed=s,
                    i2_errors=a[j],
                    i3_errors=b[j],
                    delta_ce=diffs[j],
                    delta_asr_pp=pct(b[j] - a[j], k),
                )
            )
        if c != "ALL":
            best_by_class += max(int(a.sum()), int(b.sum()))
        out["A1_classes"].append(
            dict(
                **base,
                i2_errors=avg(a),
                i3_errors=avg(b),
                i2_asr_pct=pct(avg(a), k),
                i3_asr_pct=pct(avg(b), k),
                net_errors=avg(b - a),
                delta_asr_pp=pct(avg(b - a), k),
                delta_ce=avg(diffs) if k else None,
                ce_sd=float(np.std(diffs, ddof=1)) if k else None,
                asr_sd_pp=pct(float(np.std(b - a, ddof=1)), k),
                ce_signs=direction(diffs) if k else None,
                asr_signs=direction(b - a) if k else None,
                ce_wins=sum(v > 0 for v in diffs) if k else None,
                asr_wins=int((b > a).sum()) if k else None,
                chosen_by_asr=("I3" if b.sum() > a.sum() else "I2" if a.sum() > b.sum() else "tie"),
            )
        )
    # 张数按五个种子平均。百分点评估同时保留条件分母和全部图分母。
    fixed = max(int(bad[m].sum()) for m in ("I2", "I3"))
    gain = (best_by_class - fixed) / len(SEEDS)
    out["A1_bound"].append(
        dict(
            model=model,
            fixed_errors=fixed / len(SEEDS),
            oracle_errors=best_by_class / len(SEEDS),
            gain_images=gain,
            gain_clean_pp=pct(gain, n),
            gain_all_pp=pct(gain, len(clean)),
        )
    )
    restart_checks(model, clean, bad, out)


def ranks(x):
    """对并列值取平均秩，避免为 Spearman 额外依赖 SciPy。"""
    x = np.asarray(x)
    return (x[:, None] > x).sum(1) + 0.5 * (x[:, None] == x).sum(1)


def correlate(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 2:
        return None, None
    u, v = np.asarray(pairs, dtype=float).T
    if not np.ptp(u) or not np.ptp(v):
        return None, None
    return float(np.corrcoef(u, v)[0, 1]), float(np.corrcoef(ranks(u), ranks(v))[0, 1])


def class_comparison(out):
    """十类为十个描述点。主、教师各自的原图正确子集可能不同。"""
    by_model = {
        m: [r for r in out["A1_classes"] if r["model"] == m and r["class_id"] != "ALL"] for m in EXPECTED
    }
    for metric in ("delta_ce", "delta_asr_pp"):
        x, y = ([r[metric] for r in by_model[m]] for m in EXPECTED)
        for m, group in by_model.items():
            pairs = [(r["rho"], r[metric]) for r in group if r["rho"] is not None and r[metric] is not None]
            p, s = correlate([a for a, b in pairs], [b for a, b in pairs])
            out["A1_relations"].append(
                dict(model=m, metric=metric, n=len(pairs), pearson=p, spearman=s, same_nonzero_sign=None)
            )
        p, s = correlate(x, y)
        valid = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
        out["A1_relations"].append(
            dict(
                model="probe_vs_teacher",
                metric=metric,
                n=len(valid),
                pearson=p,
                spearman=s,
                same_nonzero_sign=sum(a * b > 0 for a, b in valid),
            )
        )


def restart_checks(model, clean, bad, out):
    """A2 使用共同首攻和同一个第二种子，计数仅覆盖原图正确样本。"""
    n = int(clean.sum())
    rows = []
    for j, s in enumerate(SEEDS):
        first = bad["I0"][j]
        g = clean & ~first
        # 同种子端点错集用于直接检查“总数相近是否等于命中同一批图”。
        for left, right in (("I3", "I0"), ("I2", "I0"), ("I3", "I2")):
            a, b = bad[left][j], bad[right][j]
            out["A2_same_seed"].append(
                dict(
                    model=model,
                    seed=s,
                    comparison=left + "-" + right,
                    left_only=int((a & ~b).sum()),
                    right_only=int((b & ~a).sum()),
                    both=int((a & b).sum()),
                    union=int((a | b).sum()),
                )
            )
        for k, second in enumerate(SEEDS):
            if j == k:
                continue
            added = {m: g & bad[m][k] for m in STARTS}
            for m in STARTS:
                extra = int(added[m].sum())
                union = int((first | bad[m][k]).sum())
                require(union == int(first.sum()) + extra, "并集与新增不一致")
                row = dict(
                    model=model,
                    first_seed=s,
                    second_seed=second,
                    second=m,
                    first_errors=int(first.sum()),
                    second_errors=int(bad[m][k].sum()),
                    both=int((first & bad[m][k]).sum()),
                    remaining=int(g.sum()),
                    added=extra,
                    added_on_remaining_pct=pct(extra, int(g.sum())),
                    union=union,
                    union_asr_pct=pct(union, n),
                    union_all_pct=pct(union, len(clean)),
                )
                # 净增为同一有序种子对上两种并集的差。独有与丢失可同时很大。
                for ctrl in ("I0", "I2"):
                    gain = int((added[m] & ~added[ctrl]).sum())
                    lost = int((added[ctrl] & ~added[m]).sum())
                    row.update(
                        {
                            "gain_vs_" + ctrl: gain,
                            "lost_vs_" + ctrl: lost,
                            "net_vs_" + ctrl: gain - lost,
                            "net_clean_pp_vs_" + ctrl: pct(gain - lost, n),
                            "net_all_pp_vs_" + ctrl: pct(gain - lost, len(clean)),
                        }
                    )
                rows.append(row)
    out["A2_pairs"].extend(rows)
    keys = list(rows[0])[4:]
    for m in STARTS:
        for seed in [*SEEDS, "ALL"]:
            group = [r for r in rows if r["second"] == m and (seed == "ALL" or r["first_seed"] == seed)]
            item = dict(model=model, second=m, first_seed=seed, pairs=len(group), **summary(group, keys))
            for ctrl in ("I0", "I2"):
                diffs = [r["net_vs_" + ctrl] for r in group]
                item["positive_vs_" + ctrl] = sum(v > 0 for v in diffs)
                item["negative_vs_" + ctrl] = sum(v < 0 for v in diffs)
            out["A2_summary"].append(item)


def region_checks(model, t, out):
    """B1、B2。G 保留原额外错误评价，H 只考察终点错误能否保留。"""
    clean = t["clean"][:, :, 1].astype(bool)
    full = t["I0"][:, :, 0].astype(bool)
    g, h = clean & full, clean & ~full
    local_bad = {m: (t[m][:, :, 2:4] == 0).any(axis=2) for m in REGIONS}
    missed = g.all(axis=0)
    found = {m: missed & local_bad[m].any(axis=0) for m in REGIONS}
    out["B_union"].append(
        dict(
            model=model,
            all_i0_correct=int(missed.sum()),
            s3_new=int(found["S3"].sum()),
            s3_only_vs_s2=int((found["S3"] & ~found["S2"]).sum()),
        )
    )
    for subset, mask in (("G", g), ("H", h)):
        for i, s in enumerate(SEEDS):
            take = mask[i]
            n = int(take.sum())
            base = dict(model=model, subset=subset, seed=s, n=n)
            lf, l0 = t["I0"][i, take, 1], t["clean"][i, take, 2]
            rows = {}
            for m in REGIONS:
                # a_bad 包含两侧都错的图，only_a 单列排除两侧都错的情况。
                _, _, ok_a, ok_b, a, b = t[m][i, take].T
                x, y = ok_a == 0, ok_b == 0
                d, j, w = a - b, lf + l0 - a - b, np.maximum(a, b)
                require(np.allclose(2 * w, lf + l0 - j + abs(d), rtol=0, atol=1e-10), "逐图分解不成立")
                row = dict(
                    **base,
                    method=m,
                    any_n=int((x | y).sum()),
                    a_n=int(x.sum()),
                    b_n=int(y.sum()),
                    only_a=int((x & ~y).sum()),
                    only_b=int((y & ~x).sum()),
                    both=int((x & y).sum()),
                    any_pct=pct(int((x | y).sum()), n),
                    a_pct=pct(int(x.sum()), n),
                    b_pct=pct(int(y.sum()), n),
                    direction_pp=pct(int(x.sum()) - int(y.sum()), n),
                    L0=avg(l0),
                    LF=avg(lf),
                    La=avg(a),
                    Lb=avg(b),
                    D=avg(d),
                    abs_D=avg(abs(d)),
                    D_positive_pct=pct(int((d > 0).sum()), n),
                    J=avg(j),
                    worst_ce=avg(w),
                )
                rows[m] = row
                out["B_seeds"].append(row)
            for ctrl in ("S1", "S2"):
                # 在每个种子的同一批图上做差，比较 E|D|，不能换成 |E D|。
                delta = {
                    k: rows["S3"][k] - rows[ctrl][k] if n else None
                    for k in ("any_pct", "a_pct", "b_pct", "direction_pp", "D", "abs_D", "J", "worst_ce")
                }
                gap = delta["abs_D"] / 2 if n else None
                interaction = -delta["J"] / 2 if n else None
                if n:
                    require(abs(delta["worst_ce"] - gap - interaction) < 1e-10, "配对损失分解不成立")
                out["B_contrasts"].append(
                    dict(
                        **base,
                        comparison="S3-" + ctrl,
                        any_diff_pp=delta["any_pct"],
                        a_diff_pp=delta["a_pct"],
                        b_diff_pp=delta["b_pct"],
                        direction_diff_pp=delta["direction_pp"],
                        delta_D=delta["D"],
                        delta_abs_D=delta["abs_D"],
                        delta_J=delta["J"],
                        gap_term=gap,
                        j_term=interaction,
                        delta_worst=delta["worst_ce"],
                    )
                )
        for source, target, key in (
            ("B_seeds", "B_summary", "method"),
            ("B_contrasts", "B_contrast_summary", "comparison"),
        ):
            entries = [r for r in out[source] if r["model"] == model and r["subset"] == subset]
            for group in sorted({r[key] for r in entries}):
                rows = [r for r in entries if r[key] == group and r["n"]]
                stats = summary(rows, [k for k in entries[0] if k not in ("model", "subset", "seed", key)])
                item = dict(model=model, subset=subset, valid_seeds=len(rows), **{key: group}, **stats)
                signed = (
                    ("direction_pp", "D")
                    if key == "method"
                    else (
                        "any_diff_pp",
                        "a_diff_pp",
                        "direction_diff_pp",
                        "delta_D",
                        "delta_abs_D",
                        "delta_worst",
                    )
                )
                for metric in signed:
                    item[metric + "_wins"] = sum(r[metric] > 0 for r in rows)
                out[target].append(item)
    return g, h


def trace_checks(folder, model, ids, t, masks, out, notes):
    """B3 轨迹为 [图像,10 步,16 块] 的非负一阶贡献。每图先求比例再取分位数。"""
    for i, s in enumerate(SEEDS):
        path = folder / f"trajectory_{model}_{s}.npz"
        if not path.is_file():
            notes.append("缺少 " + path.name + "，该种子的 B3 留空。")
            continue
        with np.load(path, allow_pickle=False) as data:
            index = data["index"]
            require(index.shape == (len(ids),), "轨迹索引形状错误")
            order = np.argsort(index)
            require(
                np.array_equal(index[order], ids)
                and np.array_equal(data["label"][order], t["clean"][0, :, 0]),
                path.name + " 索引或标签不符",
            )
            curve = data["contributions"][order].astype(np.float64)
        require(
            curve.shape == (len(ids), 10, 16) and np.isfinite(curve).all() and (curve >= 0).all(),
            path.name + " 轨迹形状或数值不合法",
        )
        early, late = curve[:, :5].sum((1, 2)), curve[:, 5:].sum((1, 2))
        total = early + late
        ok = total > 0
        ratio = np.divide(100 * late, total, out=np.zeros_like(total), where=ok)
        for j, idx in enumerate(ids):
            out["B3_samples"].append(
                dict(
                    model=model,
                    seed=s,
                    index=idx,
                    early=early[j],
                    late=late[j],
                    late_pct=ratio[j] if ok[j] else None,
                )
            )
        for subset, mask in (("ALL", np.ones(len(ids), bool)), ("G", masks[0][i]), ("H", masks[1][i])):
            valid = mask & ok
            x = ratio[valid]
            q = np.percentile(x, [10, 50, 90]) if x.size else [None] * 3
            # 1%、5%、10% 仅用于描述分布，不是预设的有效性门槛。
            out["B3_quantiles"].append(
                dict(
                    model=model,
                    seed=s,
                    subset=subset,
                    n=int(mask.sum()),
                    valid_n=len(x),
                    zero_total=int((mask & ~ok).sum()),
                    zero_late=int((valid & (late == 0)).sum()),
                    mean_pct=avg(x),
                    p10_pct=q[0],
                    p50_pct=q[1],
                    p90_pct=q[2],
                    below1_pct=pct(int((x < 1).sum()), len(x)),
                    below5_pct=pct(int((x < 5).sum()), len(x)),
                    below10_pct=pct(int((x < 10).sum()), len(x)),
                )
            )


def crosscheck(folder, out, notes):
    """若有原版配对表，核对每个种子的 A1 与 G，防止误读字段或混用不同运行。"""
    path = folder / "paired.csv"
    if not path.is_file():
        notes.append("缺少 paired.csv，未与上一版配对表交叉核对。")
        return
    want = {}
    for r in out["A1_seeds"]:
        if r["clean_n"]:
            key = (r["model"], r["seed"], str(r["class_id"]), "I3-I2")
            want[key] = (r["clean_n"], r["delta_ce"], r["delta_asr_pp"])
    for r in out["B_contrasts"]:
        if r["subset"] == "G" and r["n"]:
            key = (r["model"], r["seed"], "ALL", r["comparison"])
            want[key] = (r["n"], r["delta_worst"], r["any_diff_pp"])
    with path.open(encoding="utf-8-sig", newline="") as fp:
        for r in csv.DictReader(fp):
            if r["step"] != "10":
                continue
            key = (r["model"], int(r["seed"]), r["class_id"], r["comparison"])
            if key in want:
                n, ce, pp = want.pop(key)
                require(
                    n == int(r["denominator"])
                    and abs(ce - float(r["delta_ce"])) < 1e-9
                    and abs(pp - 100 * float(r["delta_error_rate"])) < 1e-9,
                    f"与 paired.csv 不一致，{key}",
                )
    require(not want, "原始配对表不全或与逐图文件不符")


def report(out, notes, source):
    """所有数值取自同一批待落盘的 CSV 行。保留正负方向，不自动宣判创新成立。"""
    lines = [
        "# V2 补充复核实验结果与研究方向建议",
        "",
        "## 背景、研究假设与数据来源",
        "",
        f"冻结运行 `{source}`。官方 CIFAR-10 验证集 5,000 张，原图判对数为主模型 2,850、教师 2,953。"
        "五个采样种子 3407–3411 复用权重和图像。教师还负责参考库，不能视为独立复现。"
        "本次只重读逐图终点与已有轨迹，不重训、不接触正式测试集。",
        "",
        "A 检验端点的类别差异和双重启的互补覆盖。B 检验完整终点的局部错误保留与方向。"
        "原判据是第 10 步条件 CE 和 G 中新增错误率 q。本次探索不替换原判据。"
        "表中 pct 为百分数，pp 为百分点，NA 为不可估计。",
        "",
    ]
    if notes:
        lines.extend(["**输入完整性提示**", "", *["- " + n for n in notes], ""])

    def fmt(v):
        if v is None:
            return "NA"
        if isinstance(v, (float, np.floating)):
            return f"{v:.7f}".rstrip("0").rstrip(".") or "0"
        return str(v)

    def table(name, headers, fields, **filters):
        lines.extend(["| " + headers.replace(" ", " | ") + " |", "|" + "---|" * len(fields.split())])
        for r in out.get(name, []):
            if all(r[k] == v for k, v in filters.items()):
                lines.append("| " + " | ".join(fmt(r[k]) for k in fields.split()) + " |")
        lines.append("")

    lines.extend(
        [
            "## A2　两次 PGD-10 的错误并集",
            "",
            "固定首攻 I0(s)，第二次用 m(t)，s≠t。E 只包含原图判对且终点判错的图。"
            "新增 = |Eₘ(t) ∖ E₀(s)|，并集 = 首攻错误数 + 新增。净增是同一对中并集之差。"
            "20 对共享轨迹，I0 双重启的正反顺序有相同并集。表内按有序对等权，不作独立显著性检验。"
            "比较的是查询图梯度预算，未计教师和建库。",
            "",
        ]
    )
    table(
        "A2_summary",
        "模型 第二条 首攻张 新增张 并集张 并集ASR% 比I0净增张 比I2净增张 胜I0对数 胜I2对数",
        "model second first_errors added union union_asr_pct net_vs_I0 net_vs_I2 positive_vs_I0 positive_vs_I2",
        first_seed="ALL",
    )
    lines.extend(
        [
            "逐首种子均值和净增见 A2_summary。若 I3 仅胜 I0，不能归因于协方差。"
            "若净增接近零，仍需看 A2_pairs 中独有和丢失张数。A2_same_seed 单列同种子终点集合。",
            "",
            "## A1　第 10 步类别差异与端点上界",
            "",
            "每类和全体均仅使用原图正确图。Δ 为 I3−I2，符号序列按种子升序，0 为持平。"
            "上界 = 各类跨种子平均翻错数的较大者之和 − 全局较好固定端点的平均翻错数。"
            "这是同一批数据上事后按类选 I2/I3 的乐观上界，不限制 I4/I5。",
            "",
        ]
    )
    table(
        "A1_bound",
        "模型 较好固定端点张 按类最优张 上界增量张 条件pp 全部图pp",
        "model fixed_errors oracle_errors gain_images gain_clean_pp gain_all_pp",
    )
    table(
        "A1_classes",
        "模型 类别 n ρ ΔCE CE方向 ΔASR(pp) ASR方向",
        "model name clean_n rho delta_ce ce_signs delta_asr_pp asr_signs",
    )
    lines.extend(
        [
            "单模型行是 ρ 与各类增量的关系，跨模型行比较同类别的两个增量。"
            "只作十类探索性描述，常量列相关系数为 NA。两模型的原图正确集合不同。",
            "",
        ]
    )
    table(
        "A1_relations",
        "模型 指标 有效类别数 Pearson Spearman 跨模型同向非零类别数",
        "model metric n pearson spearman same_nonzero_sign",
    )
    lines.extend(
        [
            "## B1　G 的新增与 H 的保留",
            "",
            "G 为原图与 I0 终点均判对，H 为原图判对但 I0 终点错误。先逐种子在各自集合求比例，再等权平均。"
            "a、b 均含同时出错，互斥计数见 B_seeds。方向差为 a−b。H 上保留错误不等于 G 上新增错误。",
            "",
        ]
    )
    table(
        "B_summary",
        "模型 集合 分区 有效种子 平均n 任侧% a% b% 方向差pp 方向正种子",
        "model subset method valid_seeds n any_pct a_pct b_pct direction_pp direction_pp_wins",
    )
    table(
        "B_contrast_summary",
        "模型 集合 对照 任侧差pp a差pp b差pp 方向差之差pp 方向胜数",
        "model subset comparison any_diff_pp a_diff_pp b_diff_pp direction_diff_pp direction_diff_pp_wins",
    )
    table("B_union", "模型 五次I0均正确 S3额外张 其中S2未发现张", "model all_i0_correct s3_new s3_only_vs_s2")
    lines.extend(
        [
            "## B2　最坏局部损失分解",
            "",
            "D = La − Lb，J = LF + L0 − La − Lb，max(La,Lb) = (LF + L0 − J + |D|)/2。"
            "L0 取原图 CE，LF 取 I0 第 10 步 CE。先逐图再平均。交换两侧会使 D 变号，但不改变最大损失。"
            "J 也包含交叉熵非线性。",
            "",
        ]
    )
    table(
        "B_summary",
        "模型 集合 分区 E(D) E(绝对D) D正% E(J) 最坏CE",
        "model subset method D abs_D D_positive_pct J worst_ce",
    )
    table(
        "B_contrast_summary",
        "模型 集合 对照 ΔD Δ绝对D/2 −ΔJ/2 Δ最坏CE",
        "model subset comparison delta_D gap_term j_term delta_worst",
    )
    lines.extend(
        [
            "## B3　后五步相对贡献",
            "",
            "每张图对 16 块求和，后五步贡献除以十步总贡献，总量为零时排除并计数。"
            "下表按种子给出全体验证图百分数，另存 G/H。1%、5%、10% 为描述阈值。"
            "若后期很小，等权归一化会提高其相对权重，无法单凭比例确定噪声或失效原因。",
            "",
        ]
    )
    if out.get("B3_quantiles"):
        table(
            "B3_quantiles",
            "模型 种子 有效n 总量零 P10% P50% P90% 低于1%的图占比% 低于5%的图占比%",
            "model seed valid_n zero_total p10_pct p50_pct p90_pct below1_pct below5_pct",
            subset="ALL",
        )
    else:
        lines.extend(["没有可用轨迹，未计算 B3。", ""])
    lines.extend(["## 结果分析、局限与下一步", ""])
    for m in EXPECTED:
        a = next(
            r
            for r in out["A2_summary"]
            if r["model"] == m and r["first_seed"] == "ALL" and r["second"] == "I3"
        )
        b = next(
            r
            for r in out["B_contrast_summary"]
            if r["model"] == m and r["subset"] == "H" and r["comparison"] == "S3-S2"
        )
        lines.append(
            f"- {m} 的 I0+I3 比两次 I0 平均净增 {a['net_vs_I0']:+.3f} 张，"
            f"比 I0+I2 净增 {a['net_vs_I2']:+.3f} 张。H 上 S3 相对 S2 的 a−b 方向差变化为 "
            f"{fmt(b['direction_diff_pp'])} 个百分点，正向种子 {b['direction_diff_pp_wins']}/{b['valid_seeds']}。"
        )
    lines.extend(
        [
            "",
            "A 若对两个对照的净增均稳定且张数值得投入，先换参考库和独立权重复核。否则暂停旧起点路线。"
            "新 A 先验证两个竞争类别是否有互补性。",
            "",
            "B 需同时看 H 上有符号方向、a 侧错误、S2 和 S1 对照。只有最大损失变化不足以支持定位能力。"
            "新 B 可先用另一条轨迹上的撤回间隔验证稳定性。冻结结果无法证明训练收益，暂不启动训练。",
            "",
        ]
    )
    return "\n".join(lines)


def run(folder, parent=None):
    folder = Path(folder).resolve()
    parent = Path(parent).resolve() if parent else folder.parent / "reviews"
    require(parent != folder and folder not in parent.parents, "请将输出放在冻结结果目录外")
    notes = []
    manifest, rho = metadata(folder, notes)
    samples = folder / "paired_samples.csv"
    pools = load_samples(samples, manifest)
    out = defaultdict(list)
    previous = None
    for m, expected in EXPECTED.items():
        ids, t = arrays(pools.pop(m))
        require(len(ids) == N and int(t["clean"][0, :, 1].sum()) == expected, "验证集规模或干净正确数不符")
        if manifest:
            require(ids == sorted(manifest["dataset"]["query_indices"]), "与验证清单中的原始索引不一致")
        labels = t["clean"][0, :, 0].tolist()
        require(previous is None or previous == (ids, labels), "两模型索引或标签不一致")
        previous = (ids, labels)
        init_checks(m, t, rho, out)
        masks = region_checks(m, t, out)
        trace_checks(folder, m, ids, t, masks, out, notes)
    class_comparison(out)
    crosscheck(folder, out, notes)
    # 先完成校验和计算，再新建目录。每次运行独立留档，不覆盖原始结果。
    text = report(out, notes, folder.name)
    root = parent / (folder.name + "_review_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    for name, rows in out.items():
        if not rows:
            continue
        with (root / (name + ".csv")).open("x", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (root / "report.md").write_text(text, encoding="utf-8")
    # 记录来源与输入指纹。回传压缩包不含逐图索引、模型、原始轨迹或服务器绝对路径。
    inputs = [folder / name for name in ("checks.json", "manifest.json", "paired_samples.csv", "paired.csv")]
    inputs.extend(folder / f"trajectory_{m}_{s}.npz" for m in EXPECTED for s in SEEDS)
    provenance = dict(
        source=folder.name,
        source_commit=manifest.get("environment", {}).get("git", {}).get("head"),
        seeds=SEEDS,
        clean_correct=EXPECTED,
        python=sys.version.split()[0],
        numpy=np.__version__,
        script_sha256=sha256(Path(__file__)),
        warnings=notes,
        input_sha256={p.name: sha256(p) for p in inputs if p.is_file()},
        rows={k: len(v) for k, v in out.items()},
    )
    (root / "review.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    bundle = parent / (root.name + ".zip")
    with ZipFile(bundle, "x", ZIP_DEFLATED) as z:
        for path in sorted(root.iterdir()):
            if path.name != "B3_samples.csv":
                z.write(path, path.name)
    return root, bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="包含 paired_samples.csv 的原始冻结结果目录")
    p.add_argument("--output-parent", type=Path, help="独立输出父目录，默认在冻结目录同级的 reviews")
    args = p.parse_args()
    try:
        root, bundle = run(args.folder, args.output_parent)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        p.error(f"复核失败，{exc}")
    print((root / "report.md").read_text(encoding="utf-8"))
    print("结果目录", root)
    print("回传压缩包", bundle)


if __name__ == "__main__":
    main()
