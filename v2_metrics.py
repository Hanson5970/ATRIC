"""V2 冻结诊断的逐图记录、分母和配对汇总。输入均为按验证顺序拼接的 CPU 张量。"""

import csv
from collections import defaultdict
from statistics import mean, stdev

import torch


INIT = ("I0", "I2", "I3")
REGIONS = ("S1", "S2", "S3")


def ratio(a, b):
    # CSV 用空字段表示 NA，零分母绝不解释为零错误率。
    return a / b if b else None


def average(values):
    return values.double().mean().item() if values.numel() else None


def init_rows(data, record, model, seed):
    """A 的 ASR 和主 CE 仅在原图正确的集合计算，保留全样本 CE 供排错。"""
    rows, pairs = [], []
    for cls in ["ALL", *range(10)]:
        selected = (torch.ones_like(data["clean_ok"]) if cls == "ALL" else data["label"] == cls)
        correct = selected & data["clean_ok"]
        n, c = int(selected.sum()), int(correct.sum())
        for j, t in enumerate(record):
            base = dict(model=model, seed=seed, class_id=cls, step=t, n=n, clean_correct=c)
            for method in INIT:
                m = data[method]
                flips = int((correct & ~m["ok"][:, j]).sum())
                linf = m["linf_255"][selected, j]
                rows.append(dict(
                    **base, method=method, flips=flips, asr=ratio(flips, c),
                    ce_clean_correct=average(m["ce"][correct, j]), ce_all=average(m["ce"][selected, j]),
                    raw_rms_255=average(m["raw_rms_255"][selected]),
                    start_rms_255=average(m["rms_255"][selected, 0]),
                    rms_255=average(m["rms_255"][selected, j]), mean_linf_255=average(linf),
                    max_linf_255=float(linf.max()) if n else None,
                    saturation=average(m["saturation"][selected, j])))
            for left, right in (("I3", "I2"), ("I3", "I0"), ("I2", "I0")):
                a, b = data[left], data[right]
                lost_a = correct & ~a["ok"][:, j]
                lost_b = correct & ~b["ok"][:, j]
                # 先做逐图配对，再取条件均值。统一在双精度下做减法。
                ce_diff = a["ce"][correct, j].double() - b["ce"][correct, j].double()
                pairs.append(pair_row("A", model, seed, cls, t, left, right, c, lost_a, lost_b,
                                      ce_diff, None))
    return rows, pairs


def pair_row(branch, model, seed, cls, step, left, right, denominator, lost_a, lost_b,
             ce_diff, energy_diff):
    added = int((lost_a & ~lost_b).sum())
    removed = int((lost_b & ~lost_a).sum())
    return dict(branch=branch, model=model, seed=seed, class_id=cls, step=step,
                comparison=left + "-" + right, denominator=denominator,
                added_errors=added, removed_errors=removed, net_errors=added - removed,
                delta_error_rate=ratio(added - removed, denominator),
                delta_ce=average(ce_diff), delta_imbalance=energy_diff)


def region_rows(data, model, seed, step):
    """B 的三个分区共用 G。若两侧均错，仍只记一张。能量按图求比例。"""
    clean = data["clean_ok"]
    g = clean & data["I0"]["ok"][:, -1]
    n, ng = len(g), int(g.sum())
    rows, pairs = [], []
    errors, worst, energy = {}, {}, {}
    for method in REGIONS:
        m = data[method]
        errors[method] = g & (~m["ok_a"] | ~m["ok_b"])
        worst[method] = torch.maximum(m["ce_a"], m["ce_b"])[g].double()
        ea, eb = m["energy_a"].double(), m["energy_b"].double()
        positive = (ea + eb) > 0
        energy[method] = (ea - eb).abs()[positive] / (ea + eb)[positive]
        extra = int(errors[method].sum())
        rows.append(dict(
            model=model, seed=seed, method=method, n=n, clean_correct=int(clean.sum()),
            g_n=ng, extra_errors=extra, q=ratio(extra, ng), worst_ce_g=average(worst[method]),
            rms_a_255=average(m["rms_a_255"]), rms_b_255=average(m["rms_b_255"]),
            imbalance=average(energy[method]), zero_energy_n=int((~positive).sum()),
            fallback_n=int(m["fallback"].sum()), fallback_rate=average(m["fallback"])))
    for control in ("S1", "S2"):
        pairs.append(pair_row("B", model, seed, "ALL", step, "S3", control, ng,
                              errors["S3"], errors[control], worst["S3"] - worst[control],
                              average(energy["S3"] - energy[control])))
    return rows, pairs


def sample_rows(data, record, model, seed):
    """每原图六行。S 组的全图正确标志与步骤损失均来自同一次 I0。"""
    # 批量转换为 Python 列表，避免在 30 万行上逐个提取标量张量。
    common = {k: data[k].tolist() for k in ("index", "label", "clean_ok", "clean_ce", "ref_ids")}
    groups = {name: {k: t.tolist() for k, t in data[name].items()} for name in INIT + REGIONS}
    for i, idx in enumerate(common["index"]):
        refs = " ".join(map(str, common["ref_ids"][i]))
        for name, group in groups.items():
            path = groups["I0"] if name in REGIONS else group
            row = dict(model=model, seed=seed, index=idx, label=common["label"][i], method=name,
                       clean_ok=common["clean_ok"][i], clean_ce=common["clean_ce"][i],
                       full_ok=path["ok"][i][-1], ref_indices=refs if name in ("I2", "I3") else "",
                       raw_rms_255=path["raw_rms_255"][i])
            for j, t in enumerate(record):
                for key in ("ce", "ok", "rms_255", "linf_255", "saturation"):
                    row[f"{key}_t{t}"] = path[key][i][j]
            for field in ("ok_a", "ok_b", "ce_a", "ce_b", "rms_a_255", "rms_b_255",
                          "energy_a", "energy_b", "fallback", "mask"):
                row[field] = group[field][i] if name in REGIONS else ""
            if name in REGIONS:
                # 按行存 16 位，b 前缀避免表格软件吞掉前导零。
                row["mask"] = "b" + "".join(str(int(v)) for v in row["mask"])
            yield row


def across_seeds(tables):
    """模型分别汇总。标准差分母为有效种子数减一，方向计数只用于资源取舍。"""
    for table, rows in tables.items():
        buckets = defaultdict(list)
        for row in rows:
            if row.get("class_id", "ALL") != "ALL":
                continue
            group = row.get("method", row.get("comparison"))
            for key, value in row.items():
                if key in ("branch", "model", "method", "comparison", "step", "class_id", "seed"):
                    continue
                buckets[row["model"], group, row.get("step"), key].append(value)
        for (model, group, t, metric), values in buckets.items():
            valid = [x for x in values if x is not None]
            yield dict(table=table, model=model, group=group, step=t, metric=metric,
                       seeds=len(values), valid_seeds=len(valid),
                       mean=mean(valid) if valid else None,
                       sample_sd=stdev(valid) if len(valid) > 1 else None,
                       positive_seeds=sum(x > 0 for x in valid) if table == "paired" else None)


def write_rows(path, rows, append=False):
    """新目录内按模型和种子顺序追加，每次写完关闭文件，保留分阶段结果。"""
    rows = iter(rows)
    first = next(rows)
    with path.open("a" if append else "x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(first))
        if not append:
            writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def mechanism_report(tables, phase, roles, seeds, classes, rhos):
    """从已写入 CSV 的同一批明细生成人读表，绝不把两个模型或五个种子并成独立样本。"""
    preview = phase == "smoke"
    title = "接口检查" if preview else "冻结模型机制验证"
    lines = [f"# V2 {title}", "",
             "本轮只核查实现和重放，不能据此筛选方法。" if preview else
             "采样种子只反映同一权重下的抽样波动。结果不代表训练收益或最终鲁棒准确率。",
             "", "各行先按模型和种子计算，随后列出均值和样本标准差。NA 表示不可估计。"
             "Δq 用百分点，其余带 % 的列用百分数。RMS 以 0–255 像素为单位。", ""]

    def show(items, field, scale=1, digits=4):
        values = [r[field] * scale for r in items if r[field] is not None]
        if not values:
            return "NA"
        result = f"{mean(values):.{digits}f}"
        if len(values) > 1:
            result += f" ± {stdev(values):.{digits}f}"
        if len(values) < len(items):
            result += f" ({len(values)}/{len(items)})"
        return result

    def table(headers, rows):
        lines.extend(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")

    for role in roles:
        def select(name):
            return [r for r in tables[name] if r["model"] == role and r.get("class_id", "ALL") == "ALL"]

        a, b, pairs = select("init_steps"), select("regions"), select("paired")
        label = "主模型 · 半批 PGD 加干净图" if role == "probe" else "同源复核 · 全批 PGD 教师"
        lines.extend([f"## {label}", "",
                      f"共 {a[0]['n']} 张验证图，原图判对 {a[0]['clean_correct']} 张。"
                      f"采样种子为 {', '.join(map(str, seeds))}。", "",
                      "### B　同一条 I0 轨迹的局部错误", "",
                      "G 只含原图和完整 PGD-10 均正确的图。q 是 G 内任一侧出错的比例，"
                      "最坏 CE 先逐图取两侧较大值，再在 G 内平均。RMS 与退回比例覆盖全部图，"
                      "能量偏差只在总能量非零的图上平均。", ""])
        rows = []
        for name in REGIONS:
            group = [r for r in b if r["method"] == name]
            rows.append([name, show(group, "g_n", 1, 1), show(group, "extra_errors", 1, 1),
                         show(group, "q", 100, 3), show(group, "worst_ce_g", 1, 6),
                         show(group, "rms_a_255"), show(group, "rms_b_255"),
                         show(group, "imbalance", 100, 3), show(group, "fallback_rate", 100, 3),
                         show(group, "zero_energy_n", 1, 1)])
        table(["分区", "G 张数", "额外错误张数", "q %", "最坏 CE", "RMS a", "RMS b",
               "能量偏差 %", "退回 %", "零能量张数"], rows)
        lines.extend(["### A　S0 下的起点比较", "",
                      "ASR 和主 CE 的分母为原图正确数。RMS 与饱和比例覆盖全部图。"
                      "第 0 步是已投影的起点。原始 RMS 在投影前计算。", ""])
        rows = []
        for t in sorted({r["step"] for r in a}):
            for name in INIT:
                group = [r for r in a if r["method"] == name and r["step"] == t]
                rows.append([name, t, show(group, "flips", 1, 1), show(group, "asr", 100, 3),
                             show(group, "ce_clean_correct", 1, 6), show(group, "raw_rms_255"),
                             show(group, "rms_255"), show(group, "saturation", 100, 2)])
        table(["起点", "步", "翻错张数", "ASR %", "主 CE", "原始 RMS", "当前 RMS", "饱和 %"], rows)
        lines.extend(["### 第 10 步的逐种子配对差", "",
                      "每个差值均为前者减后者。B 列括号表示新增错误张数和减少错误张数。"
                      "正差表示该机制产生更多错误或更高损失。", ""])
        rows, wins_b, wins_a, valid_b, valid_a = [], 0, 0, 0, 0
        for seed in seeds:
            p = {r["comparison"]: r for r in pairs if r["step"] == 10 and r["seed"] == seed}
            u, v = p["S3-S1"], p["S3-S2"]
            if u["denominator"]:
                valid_b += 1
                wins_b += int(u["net_errors"] > 0 and v["net_errors"] > 0)
            if p["I3-I2"]["denominator"]:
                valid_a += 1
                wins_a += int(p["I3-I2"]["delta_ce"] > 0)
            local = [show([r], "delta_error_rate", 100, 4)
                     + f" (+{r['added_errors']}/−{r['removed_errors']})" for r in (u, v)]
            init = [show([p[name]], "delta_ce", 1, 7) for name in ("I3-I2", "I3-I0", "I2-I0")]
            rows.append([seed, *local, show([u], "delta_imbalance", 100, 4), *init])
        table(["种子", "S3−S1 Δq", "S3−S2 Δq", "S3−S1 能量偏差差值 (百分点)",
               "I3−I2 ΔCE", "I3−I0 ΔCE", "I2−I0 ΔCE"], rows)
        if not preview:
            b_count = f"{wins_b}/{valid_b}" if valid_b else "NA"
            a_count = f"{wins_a}/{valid_a}" if valid_a else "NA"
            lines.extend([f"S3 同时高于 S1、S2 的有效种子数为 {b_count}。"
                          f"I3 的主 CE 高于 I2 的有效种子数为 {a_count}。"
                          "至少四个种子同向只供安排资源，仍应核查效应大小、能量偏差与逐类差异。", ""])
    lines.extend(["## 固定参考库的类别校准", "",
                  "ρ 仅为后续收缩实验的诊断量。本轮 I2 固定为 0，I3 固定为 1。", ""])
    table(["类别", "ρ"], [[c, f"{r:.8f}"] for c, r in zip(classes, rhos)])
    return "\n".join(lines)
