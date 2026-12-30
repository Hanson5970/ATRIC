"""V2 第一阶段入口。只用训练集划出的验证图做冻结诊断，无训练和正式测试功能。"""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

if __name__ == "__main__":
    # 必须在 CUDA 初始化前设置，配合确定性算子检查。
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torchvision
import torchattacks

from adv_generator.v2_init import ReferenceBank, fgsm_deltas, reference_ids
from adv_generator.v2_regions import SampleError
from robust_cifar10 import CIFAR10_CLASSES, cifar10, load_classifier, make_loader, split_indices
from train_conditional import IndexedSubset
from v2_metrics import (
    INIT, REGIONS, across_seeds, init_rows, mechanism_report, region_rows, sample_rows, write_rows,
)
from v2_probe import check_baseline, clean_predictions, evaluate_seed


ROOT = Path(__file__).resolve().parent
SOURCES = ("diagnose_v2.py", "v2_probe.py", "v2_metrics.py", "adv_generator/v2_regions.py",
           "adv_generator/v2_init.py", "adv_generator/conditional_pfd.py", "robust_cifar10.py",
           "train_conditional.py", "networks/xception_net.py")
# 用训练记录核对身份，尤其要防止把反馈实验里的 Clean 当成原始 pgd-clean。
EXPECTED = {"probe": ("pgd-clean", 5, 2850), "teacher": ("pgd", 10, 2953)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/thesis_v2.json"))
    parser.add_argument("--phase", choices=["smoke", "frozen"], default="smoke")
    parser.add_argument("--limit", type=int, help="smoke 支持更小的排错子集，frozen 固定 5000")
    parser.add_argument("--seed", type=int, help="仅适用于 smoke，默认 3407")
    parser.add_argument("--batch-size", type=int, help="默认 64，减小后须在相同批量下重做检查")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-parent", type=Path)
    parser.add_argument("--probe-checkpoint", type=Path)
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--smoke-dir", type=Path, help="指定已通过的检查目录，默认按配置自动查找")
    args = parser.parse_args(argv)
    args.plan = (ROOT / args.plan).resolve()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    validate_plan(plan)
    phase = plan["phases"][args.phase]
    args.limit = phase["limit"] if args.limit is None else args.limit
    if args.phase == "smoke":
        if not 0 < args.limit <= phase["limit"] or args.smoke_dir:
            parser.error("smoke 的 limit 必须在 1–128 之间，不能指定 --smoke-dir")
        args.seeds = [phase["seed"] if args.seed is None else args.seed]
    else:
        if args.seed is not None or args.limit != phase["limit"]:
            parser.error("frozen 固定 5000 张和五个采样种子，不能单独指定 seed")
        args.seeds = phase["seeds"]
    args.targets = phase["targets"]
    args.batch_size = plan["screen_train"]["batch_size"] if args.batch_size is None else args.batch_size
    if args.batch_size < 1:
        parser.error("批量必须为正整数")
    args.seed = args.seeds[0]
    args.download, args.workers = False, 0
    for key, section in (("data_root", "dataset"), ("output_parent", "project"),
                         ("probe_checkpoint", "model"), ("teacher_checkpoint", "model")):
        setattr(args, key, (ROOT / (getattr(args, key) or plan[section][key])).resolve())
    if args.smoke_dir:
        args.smoke_dir = (ROOT / args.smoke_dir).resolve()
    return args, plan


def validate_plan(p):
    """拒绝不受支持的方案，避免记录的组别、模型、步数或空间尺寸与实际计算不符。"""
    a, b, d, m = p["initialization"], p["spatial"], p["dataset"], p["model"]
    attack, phases = p["attack"], p["phases"]
    required = [
        (p, dict(schema_version="2.0")),
        (p["project"], dict(overwrite=False)),
        (d, dict(dataset="CIFAR-10", split_seed=3407, train_n=45000, val_n=5000,
                 transform="ToTensor", normalization="in_model", download=False)),
        (m, dict(backbone="Xception", num_classes=10, teacher_check_separate=True)),
        (attack, dict(norm="Linf", eps_255=4, alpha_255=2, steps=10, loss="cross_entropy",
                      targeted=False, inner_mode="eval", project_after_every_step=True,
                      pixel_range=[0, 1])),
        (phases["smoke"], dict(split="val", limit=128, seed=3407, targets=["probe"],
                               indices="first_n_split_order", update_model=False)),
        (phases["frozen"], dict(split="val", limit=5000, seeds=list(range(3407, 3412)),
                                targets=["probe", "teacher"], update_model=False)),
        (a, dict(first=list(INIT), steps_to_record=[0, 1, 3, 5, 10], k=16, covariance_divisor="K")),
        (a["methods"], dict(I0="uniform", I2="class_diagonal", I3="class_full_covariance")),
        (a["bank"], dict(attack="FGSM", use_signed_actual_delta=True, only_train_split=True,
                         per_class=100, generation_per_class=64, calibration_per_class=36,
                         exclude_query_by_dataset_index=True, replacement=False)),
        (a["calibration"], dict(blocks=2, block_size=16, repetitions=8,
                                disjoint_within_repeat=True, empty_denominator_rho=0)),
        (b, dict(first=list(REGIONS), init="I0", grid=[4, 4], block_px=[8, 8],
                 update_indices_zero_based=dict(early=list(range(5)), late=list(range(5, 10))),
                 pair_order="ascending_final_block_energy", tie="seeded_coin_per_pair",
                 degenerate_fallback="S1", mask_only_delta=True, renormalize_local=False,
                 diagnose_all_images=True)),
        (b["methods"], dict(S0="off", S1="random_per_pair", S2="first_gradient_abs_sum",
                           S3="late_minus_early")),
    ]
    for section, expected in required:
        for key, value in expected.items():
            if section.get(key) != value:
                raise ValueError(f"本轮协议要求 {key}={value}，实为 {section.get(key)}")


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_sha(model):
    # 包含网络参数、BN 运行统计量及计数器，避免在 GPU 留第二份权重。
    h = hashlib.sha256()
    for key, t in model.state_dict().items():
        h.update(key.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def version_info(device):
    try:
        def git(*cmd):
            return subprocess.check_output(["git", *cmd], cwd=ROOT, stderr=subprocess.DEVNULL,
                                           encoding="utf-8", errors="replace").strip()
        revision = dict(head=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                        status=git("status", "--short"))
    except (OSError, subprocess.CalledProcessError):
        revision = dict(head=None, branch=None, status="未检测到 Git 元数据")
    return dict(git=revision, source_sha256={p: file_sha(ROOT / p) for p in SOURCES},
                python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
                torchvision=torchvision.__version__, torchattacks=torchattacks.__version__,
                numpy=np.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device=str(device), device_name=torch.cuda.get_device_name(device)
                if device.type == "cuda" else platform.processor(),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))


def verify_checkpoint(role, state, plan):
    cfg = state["settings"]
    method, epoch, expected_clean = EXPECTED[role]
    d, a = plan["dataset"], plan["attack"]
    expected = dict(method=method, seed=3407, split_seed=d["split_seed"], val_size=d["val_n"],
                    eps=a["eps_255"], pgd_alpha=a["alpha_255"], train_pgd_steps=a["steps"],
                    eval_pgd_steps=20, batch_size=64, lr=0.0002)
    errors = [f"{k}={cfg.get(k)} (应为 {v})" for k, v in expected.items() if cfg.get(k) != v]
    if state["epoch"] != epoch:
        errors.append(f"epoch={state['epoch']} (应为 {epoch})")
    if cfg.get("feedback") or "feedback_train" in str(cfg.get("output", "")):
        errors.append("误用反馈实验检查点")
    acc = state.get("val_metrics", {}).get("clean_acc")
    if acc is not None and not math.isclose(acc * d["val_n"], expected_clean, abs_tol=0.01):
        errors.append(f"保存的 clean_acc={acc} 和历史 {expected_clean}/{d['val_n']} 不符")
    if errors:
        raise ValueError(f"{role} 检查点不匹配，" + "，".join(errors))


def read_inputs(args, plan, device, manifest):
    """只读取 train=True 的 50,000 张。完整划分后取验证前缀，严禁用查询子集重划分。"""
    paths = {role: getattr(args, role + "_checkpoint") for role in EXPECTED}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if not args.data_root.is_dir():
        missing.append(str(args.data_root))
    if missing:
        raise FileNotFoundError("缺少真实实验输入，" + "，".join(missing))
    data = cifar10(args, train=True)
    d = plan["dataset"]
    if (tuple(data.classes) != CIFAR10_CLASSES or len(data) != d["train_n"] + d["val_n"]
            or torch.bincount(torch.tensor(data.targets)).tolist() != [5000] * 10):
        raise ValueError("CIFAR-10 训练源的类别顺序或各类样本数异常")
    train, val = split_indices(data, d["split_seed"], d["val_n"])
    if len(set(train) | set(val)) != len(data) or set(train) & set(val):
        raise ValueError("训练与验证划分不完整或有重叠")
    # 同时记录类别排列及读取格式。目录版不得被同样张数的二进制版静默替代。
    h = hashlib.sha256(bytes(data.targets))
    if hasattr(data, "samples"):
        for path, _ in data.samples:
            h.update(Path(path).relative_to(args.data_root).as_posix().encode())
    elif hasattr(data, "data"):
        for start in range(0, len(data), 512):
            h.update(data.data[start:start + 512].tobytes())
    manifest["dataset"] = dict(reader=type(data).__name__, classes=list(data.classes),
                               order_sha256=h.hexdigest(), train_n=len(train), val_n=len(val),
                               val_indices=val, query_indices=val[:args.limit])
    models, info = {}, {}
    manifest["checkpoints"] = info
    for role, path in paths.items():
        model, state = load_classifier(path, device)
        info[role] = dict(path=str(path), sha256=file_sha(path), epoch=state["epoch"],
                          settings=state["settings"], val_metrics=state.get("val_metrics"))
        verify_checkpoint(role, state, plan)
        saved_root = state["settings"].get("data_root")
        if saved_root and Path(str(saved_root).replace("\\", "/")).name != args.data_root.name:
            # 历史权重没有逐图哈希。目录改名时标记风险，并在全量前复算历史正确数。
            info[role]["data_root_warning"] = "原训练路径与当前数据目录名称不同，需核对读取格式和顺序"
            print(f"{role} 原数据目录 {saved_root}，当前 {args.data_root}。请核对读取格式和顺序。")
        models[role] = model.eval().requires_grad_(False)
        info[role]["state_sha256"] = model_sha(model)
        print(f"{role} 轮次 {state['epoch']}，权重 SHA256 {info[role]['sha256'][:16]}", flush=True)
        del state
    return data, train, val, models

def save_json(path, obj):
    # 只在本次新建的目录中做原子更新，中断时保留上一次完整的清单。
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def protocol_sha(manifest):
    # 比较两阶段实际共用的条件，排除时间、输出目录、目标列表与验证前缀长度。
    env = {k: v for k, v in manifest["environment"].items() if k != "git"}
    data = {k: v for k, v in manifest["dataset"].items() if k != "query_indices"}
    common = [env, data, manifest["plan"], manifest["checkpoints"], manifest["bank"],
              manifest["args"]["batch_size"]]
    return hashlib.sha256(json.dumps(common, sort_keys=True, default=str).encode()).hexdigest()


def passed_smoke(args, protocol):
    folders = [args.smoke_dir] if args.smoke_dir else sorted(
        args.output_parent.glob("smoke_3407_*"), reverse=True)
    for directory in folders:
        try:
            check = json.loads((directory / "checks.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (check.get("status") == "passed" and check.get("phase") == "smoke"
                and check.get("protocol_sha256") == protocol and check.get("limit") == 128
                and check.get("seeds") == [3407] and check.get("replay") is True):
            return directory
    raise ValueError("未找到同代码、配置、设备、模型和参考库的 128 张通过记录，请先运行 --phase smoke")


def build_reference(args, data, train, val, teacher, plan, device, manifest):
    begin = perf_counter()
    cfg = plan["initialization"]
    ids = reference_ids(data.targets, train, val, cfg["bank"])
    loader = make_loader(IndexedSubset(data, ids.flatten().tolist()), args)
    deltas = fgsm_deltas(teacher, loader, device, plan["attack"]["eps_255"] / 255, ids)
    bank = ReferenceBank(ids, deltas, cfg)
    manifest["bank"] = dict(generation=bank.ids.tolist(), calibration=bank.cal_ids.tolist(),
                            delta_sha256=hashlib.sha256(deltas.numpy().tobytes()).hexdigest(),
                            rho_by_class=[bank.rho(c) for c in range(10)])
    manifest["bank_seconds"] = perf_counter() - begin
    return bank


def check_frozen(models, manifest):
    for role, model in models.items():
        if (any(layer.training for layer in model.modules())
                or any(p.requires_grad or p.grad is not None for p in model.parameters())
                or model_sha(model) != manifest["checkpoints"][role]["state_sha256"]):
            raise RuntimeError(f"{role} 参数、梯度、BN 缓存或模型模式发生变化")


def output_seed(folder, data, role, seed, record, tables):
    """每个模型、种子单独保存轨迹。两张主表和逐图标记含模型列，始终分模型配对。"""
    b, bp = region_rows(data, role, seed, record[-1])
    a, ap = init_rows(data, record, role, seed)
    append = bool(tables["regions"])
    for name, rows in (("regions", b), ("init_steps", a), ("paired", bp + ap)):
        write_rows(folder / (name + ".csv"), rows, append)
        tables[name].extend(rows)
    write_rows(folder / "paired_samples.csv", sample_rows(data, record, role, seed), append)
    with (folder / f"trajectory_{role}_{seed}.npz").open("xb") as out:
        np.savez(out, index=data["index"].numpy(), label=data["label"].numpy(),
                 **{k: t.numpy() for k, t in data["trace"].items()})
    lines = [f"{r['method']} {r['extra_errors']}/{r['g_n']}" for r in b]
    main = next(r for r in ap if r["class_id"] == "ALL" and r["comparison"] == "I3-I2"
                and r["step"] == record[-1])
    print(f"{role} 种子 {seed}，B 额外错误数/G " + "，".join(lines)
          + f"，A 第 10 步 I3−I2 条件 CE 差 {main['delta_ce']}", flush=True)


def run(args, plan, folder, manifest, checks):
    device = torch.device(args.device)
    torch.manual_seed(plan["dataset"]["split_seed"])
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    manifest["environment"] = version_info(device)
    head = manifest["environment"]["git"]["head"]
    if not head or not head.startswith(plan["project"]["snapshot"]):
        print("当前 Git 版本与交接快照不同或无 Git 元数据，已在清单中记录实际代码哈希。", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    data, train, val, models = read_inputs(args, plan, device, manifest)
    checks["split_and_checkpoints"] = True
    bank = build_reference(args, data, train, val, models["teacher"], plan, device, manifest)
    checks["bank_disjoint_and_finite"] = True
    # 缓存验证图约 59 MiB，所有采样种子和检查点共用。原始索引检查也覆盖尾批。
    chosen = val[:args.limit]
    batches = list(make_loader(IndexedSubset(data, chosen), args))
    if torch.cat([b[2] for b in batches]).tolist() != chosen:
        raise ValueError("验证加载顺序不符或尾批丢失")
    checks["validation_order"] = True
    # 路径相同也可能换过图。两阶段额外对照真实读入的前 128 张浮点像素。
    prefix = torch.cat([b[0] for b in batches[:math.ceil(128 / args.batch_size)]])[:128]
    manifest["dataset"]["prefix_pixels_sha256"] = hashlib.sha256(prefix.numpy().tobytes()).hexdigest()
    checks["protocol_sha256"] = protocol_sha(manifest)
    if args.phase == "frozen":
        checks["smoke_dir"] = str(passed_smoke(args, checks["protocol_sha256"]))
    save_json(folder / "manifest.json", manifest)
    tables = dict(regions=[], init_steps=[], paired=[])
    record = plan["initialization"]["steps_to_record"]
    # 扩大实验前同时核对两份权重，避免在发现教师数据错位前已完成主模型五次诊断。
    originals = {}
    for role in args.targets:
        model = models[role]
        clean = clean_predictions(model, batches, device)
        originals[role] = clean
        correct = sum(int(c.sum()) for c, _ in clean)
        print(f"{role} 原图判对 {correct}/{len(chosen)}", flush=True)
        if args.phase == "frozen" and correct != EXPECTED[role][2]:
            raise ValueError(f"{role} 干净正确数 {correct} 与历史 {EXPECTED[role][2]} 不符，"
                             "请检查权重、数据读取格式、划分和数值环境")
        if args.phase == "smoke":
            checks["baseline"] = check_baseline(model, batches[0], device, plan["attack"], args.seed)
    for role in args.targets:
        model, clean = models[role], originals[role]
        for seed in args.seeds:
            begin = perf_counter()
            result = evaluate_seed(model, batches, clean, bank, device, seed, plan)
            if args.phase == "smoke":
                # 固定同一参考库和原图预测，完整重放 I0/S1/S2/S3/I2/I3。
                evaluate_seed(model, batches, clean, bank, device, seed, plan, replay=result)
                checks["replay"] = True
            seconds = perf_counter() - begin
            check_frozen(models, manifest)
            output_seed(folder, result, role, seed, record, tables)
            checks["completed"].append(dict(model=role, seed=seed, n=len(chosen), clean_correct=correct,
                                            finite=True, budget=True, complementary=True,
                                            energy_conserved=True, model_unchanged=True,
                                            seconds_including_replay=seconds))
            save_json(folder / "checks.json", checks)
            del result
    write_rows(folder / "summary.csv", across_seeds(tables))
    report = mechanism_report(tables, args.phase, args.targets, args.seeds, data.classes,
                              manifest["bank"]["rho_by_class"])
    with (folder / "report.md").open("x", encoding="utf-8") as out:
        out.write(report)
    if device.type == "cuda":
        manifest["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)


def main(argv=None):
    args, plan = parse_args(argv)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = args.output_parent / f"{args.phase}_{args.seed}_{stamp}_{uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=False)
    print(f"本次输出 {folder}", flush=True)
    manifest = dict(plan=plan, args=vars(args), output=folder, start=datetime.now().isoformat())
    checks = dict(status="running", phase=args.phase, seeds=args.seeds, limit=args.limit,
                  failed_indices=[], replay=None, completed=[])
    start = perf_counter()
    try:
        run(args, plan, folder, manifest, checks)
        checks["status"] = "passed"
    except BaseException as exc:
        checks.update(status="failed", error=f"{type(exc).__name__} {exc}")
        if isinstance(exc, SampleError):
            checks["failed_indices"] = exc.indices
        raise
    finally:
        manifest["elapsed_seconds"] = perf_counter() - start
        save_json(folder / "manifest.json", manifest)
        save_json(folder / "checks.json", checks)
    print(f"全部检查通过，结果目录 {folder}", flush=True)
    return folder


if __name__ == "__main__":
    main()
