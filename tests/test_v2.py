"""V2 数值测试。使用合成张量和冻结小模型，无需下载数据、权重或 BASNet。"""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from adv_generator.v2_regions import (
    SampleError, Trajectory, block_sum, local_metrics, local_views, partitions, pgd_path,
)


EPS = 4 / 255
ALPHA = 2 / 255
STEPS = (0, 1, 3, 5, 10)


def setUpModule():
    # 小张量在多核服务器上不需要几十条并行线程。测试结束还原原设置。
    threads = torch.get_num_threads()
    unittest.addModuleCleanup(torch.set_num_threads, threads)
    torch.set_num_threads(min(4, threads))


def tiny_model():
    # 含 BN 和 Dropout，可检测错误的训练模式、随机性和缓冲区更新。
    return nn.Sequential(nn.BatchNorm2d(3), nn.Dropout(0.3), nn.Flatten(),
                         nn.Linear(3072, 10)).requires_grad_(False)


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(310)
        self.x = torch.rand(4, 3, 32, 32)
        self.y = torch.tensor([0, 1, 2, 3])
        self.model = tiny_model()
        self.ids = [18, 27, 41, 92]
        self.kw = dict(eps=EPS, alpha=ALPHA, steps=10, record=STEPS)

    def test_baseline_and_observer(self):
        # 复位同一随机流，先得到旧版实际使用的起点，再对比 PGD 逐像素终点。
        from robust_cifar10 import pgd
        model = self.model.eval()
        original = {k: t.clone() for k, t in model.state_dict().items()}
        attack = pgd(model, SimpleNamespace(eps=4, pgd_alpha=2), 10)
        torch.manual_seed(3407)
        old = attack(self.x, self.y)
        torch.manual_seed(3407)
        start = torch.empty_like(self.x).uniform_(-EPS, EPS)
        model.train()
        model[0].eval()
        trace = Trajectory()
        new, stats = pgd_path(model, self.x, self.y, start, self.ids, observer=trace, **self.kw)
        plain, _ = pgd_path(model, self.x, self.y, start, self.ids, **self.kw)
        self.assertTrue(torch.equal(new, old) and torch.equal(new, plain))
        self.assertTrue(model.training and not model[0].training)
        self.assertTrue(all(torch.equal(t, original[k]) for k, t in model.state_dict().items()))
        self.assertFalse(new.requires_grad)
        self.assertEqual(tuple(stats), STEPS)
        self.assertEqual(trace.scores()[0].shape, (4, 10, 16))
        raw = (self.x + start).clamp(0, 1)
        expected = nn.functional.cross_entropy(model.eval()(raw), self.y, reduction="none")
        torch.testing.assert_close(stats[0]["ce"], expected)
        self.assertTrue(all((s["linf_255"] <= 4 + 255e-6).all() for s in stats.values()))

    def test_projection_and_static_gradient(self):
        # 第一个块同时含正、负、零位移，必须先逐元素取正再按块求和。
        trace = Trajectory()
        g = torch.zeros_like(self.x)
        g[:, :, 0, :3] = torch.tensor([1., 2., 3.])
        dz = torch.zeros_like(g)
        dz[:, :, 0, :3] = torch.tensor([1., -2., 0.])
        trace(0, g, dz)
        trace(1, torch.ones_like(g), torch.zeros_like(g))
        self.assertTrue((trace.static[:, 0] == 18).all())
        self.assertTrue((trace.contributions[0][:, 0] == 3).all())
        self.assertTrue(trace.scores(split=1)[2].all())
        # 黑、白像素处梯度朝外时，投影后无位移，即便梯度非零也不计贡献。
        model = nn.Sequential(nn.Flatten(), nn.Linear(3072, 2, bias=False)).requires_grad_(False)
        model[1].weight[0].zero_()
        model[1].weight[1].fill_(0.0001)
        x = torch.stack([torch.ones_like(self.x[0]), torch.zeros_like(self.x[0])])
        trace = Trajectory()
        z, _ = pgd_path(model, x, self.y[:2], x * 0, self.ids[:2], observer=trace, **self.kw)
        self.assertTrue(torch.equal(z, x))
        self.assertTrue((trace.static > 0).all())
        self.assertFalse(trace.scores()[0].any())

    def test_window_shares_and_ties(self):
        # 每个窗口先合计再归一化；第二张两个窗口分布完全相同，应直接复用 S1。
        trace = Trajectory()
        trace.contributions = [torch.zeros(2, 16) for _ in range(10)]
        trace.contributions[0][:, 0] = 3
        trace.contributions[4][:, 1] = 1
        trace.contributions[5][:, 0] = 2
        trace.contributions[9][:, 1] = 2
        trace.contributions[9][1, 0] = 4
        _, dyn, fallback = trace.scores()
        torch.testing.assert_close(dyn[0, :2], torch.tensor([-0.25, 0.25]))
        self.assertEqual(fallback.tolist(), [False, True])
        coins = torch.tensor([[1, 0] * 4, [0, 1] * 4], dtype=torch.bool)
        masks, _, pairs = partitions(self.x[:2] * 0, dyn * 0, dyn, fallback, coins)
        self.assertEqual(pairs[0].flatten().tolist(), list(range(16)))
        self.assertTrue(torch.equal(masks["S1"], masks["S2"]))
        self.assertTrue(torch.equal(masks["S1"][1], masks["S3"][1]))
        self.assertEqual(masks["S1"][0, :4].tolist(), [True, False, False, True])
        self.assertEqual(masks["S3"][0, :2].tolist(), [False, True])

    def test_complements(self):
        full = (self.x + EPS * torch.randn_like(self.x)).clamp(0, 1)
        full = self.x + (full - self.x).clamp(-EPS, EPS)
        coins = torch.rand(4, 8) < 0.5
        masks, energy, pairs = partitions(full - self.x, torch.rand(4, 16), torch.rand(4, 16),
                                          torch.zeros(4, dtype=torch.bool), coins)
        torch.testing.assert_close(energy.gather(1, pairs.flatten(1)), energy.sort(1).values)
        self.assertEqual(block_sum(torch.ones_like(self.x))[0].tolist(), [192.] * 16)
        for mask in masks.values():
            sides = mask.gather(1, pairs.flatten(1)).reshape(4, 8, 2)
            self.assertTrue((sides.sum(2) == 1).all())
            a, b = local_views(self.x, full, mask)
            self.assertFalse(((a != self.x) & (b != self.x)).any())
            torch.testing.assert_close((a - self.x) + (b - self.x), full - self.x)
            m = local_metrics(self.model, self.x, self.y, full, mask, self.ids, EPS)
            torch.testing.assert_close(m["energy_a"] + m["energy_b"], energy.sum(1))

    def test_failure_indices_and_mode(self):
        bad = self.x.clone()
        bad[2, 1, 1, 1] = float("inf")
        with self.assertRaises(SampleError) as caught:
            pgd_path(self.model, self.x, self.y, bad, self.ids, **self.kw)
        self.assertEqual(caught.exception.indices, [41])

        def broken(*args):
            raise RuntimeError("测试异常退出")

        with self.assertRaises(RuntimeError):
            pgd_path(self.model, self.x, self.y, self.x * 0, self.ids, observer=broken, **self.kw)
        self.assertTrue(self.model.training and self.model[0].training)


class InitializationTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        import json
        path = Path(__file__).resolve().parents[1] / "configs" / "thesis_v2.json"
        self.settings = json.loads(path.read_text(encoding="utf-8-sig"))["initialization"]
        torch.manual_seed(3407)

    def test_small_matrix_and_projection_solution(self):
        from adv_generator.v2_init import offdiag_inner, optimal_rho
        a, b = torch.randn(2, 8, 16, 7, dtype=torch.double)
        a, b = (x - x.mean(1, keepdim=True) for x in (a, b))

        def explicit(x):
            c = x.transpose(1, 2) @ x / x.size(1)
            c.diagonal(dim1=1, dim2=2).zero_()
            return c

        true = (explicit(a) * explicit(b)).sum((1, 2))
        torch.testing.assert_close(offdiag_inner(a, b), true, atol=1e-12, rtol=1e-12)
        u = explicit(a)
        for scale, target in ((1., 1.), (2., 0.8), (-1., 0.)):
            v = u * scale
            rho = optimal_rho((u * v).sum((1, 2)), u.square().sum((1, 2)),
                              v.square().sum((1, 2)))
            self.assertAlmostEqual(rho, target)
        z = torch.zeros(8)
        self.assertEqual(optimal_rho(z, z, z), 0.)
        # 两组内积符号不同，逐组先截断/求均值会给出错误答案。
        self.assertAlmostEqual(optimal_rho(torch.tensor([2., -1.]), torch.tensor([4., 1.]),
                                           torch.ones(2)), 2 / 7)

    def test_gaussian_marginals_and_correlation(self):
        from adv_generator.v2_init import gaussian_parts, shrink_sample
        n = 100000
        # 两列残差完全同步，第三列恒为 2，其相关系数没有定义。
        refs = torch.tensor([[-1., -1., 2.], [1., 1., 2.]]).expand(n, -1, -1)
        parts = gaussian_parts(refs, torch.randn(n, 2), torch.randn(n, 3))
        for r in (0., 0.5, 1.):
            z = shrink_sample(parts, r)
            cov = torch.cov(z[:, :2].T, correction=0)
            torch.testing.assert_close(cov, torch.tensor([[1., r], [r, 1.]]), atol=0.02, rtol=0)
            self.assertAlmostEqual(float(torch.corrcoef(z[:, :2].T)[0, 1]), r, delta=0.02)
            self.assertTrue((z[:, 2] == 2).all())
            self.assertTrue((z[:, :2].mean(0).abs() < 0.02).all())

    def test_i3_legacy_formula_and_zero_residuals(self):
        from adv_generator.conditional_pfd import local_sample
        from adv_generator.v2_init import gaussian_parts, shrink_sample, calibration_rho
        refs = torch.randn(6, 16, 3, 32, 32)
        u, v = torch.randn(6, 16), torch.randn(6, 3, 32, 32)
        parts = gaussian_parts(refs, u, v)
        torch.testing.assert_close(shrink_sample(parts, 1), local_sample(refs, u, 1.))
        self.assertFalse(torch.equal(shrink_sample(parts, 0), local_sample(refs, u, 0.)))
        self.assertEqual(calibration_rho(torch.zeros(32, 4), torch.arange(32).view(1, 2, 16)), 0)
        fixed = gaussian_parts(torch.ones_like(refs), u, v)
        self.assertTrue((shrink_sample(fixed, 0.5) == 1).all())

    def test_splits_sampling_and_loo(self):
        from adv_generator.v2_init import (
            ReferenceBank, calibration_draws, calibration_rho, reference_ids,
        )
        from robust_cifar10 import split_indices
        labels = torch.arange(50000) % 10
        train, val = split_indices(labels, 3407, 5000)
        ids = reference_ids(labels, train, val, self.settings["bank"])
        bank = ReferenceBank(ids, torch.randn(10, 100, 3, 2, 2), self.settings)
        self.assertEqual((bank.ids.numel(), bank.cal_ids.numel()), (640, 360))
        self.assertEqual(len(set(ids.flatten().tolist()) & set(val)), 0)
        self.assertEqual(len(set(ids.flatten().tolist())), 1000)
        with self.assertRaises(ValueError):
            reference_ids(labels, train, val + [int(ids[0, 0])], self.settings["bank"])
        # 乱序模拟训练图本身既可能在生成池也可能在校准池。
        idx = ids.flatten()[torch.randperm(1000)]
        rows = bank.sample_rows(labels[idx], idx.tolist(), 3407)
        selected = bank.ids[labels[idx, None], rows]
        self.assertTrue((selected != idx[:, None]).all())
        self.assertTrue((labels[selected] == labels[idx, None]).all())
        self.assertTrue((selected.sort(1).values.diff(dim=1) > 0).all())
        for c in range(10):
            excluded = int(bank.cal_ids[c, 0])
            draws = calibration_draws(bank.cal_ids[c], c, bank.calibration, excluded)
            self.assertEqual(draws.shape, (8, 2, 16))
            self.assertTrue((bank.cal_ids[c][draws] != excluded).all())
            self.assertTrue(all(len(pair.unique()) == 32 for pair in draws))
            self.assertEqual(bank.rho(c, excluded), calibration_rho(bank.cal_deltas[c], draws))
            self.assertEqual(bank.rho(c), bank.rho(c, val[0]))

    def test_independent_rng_and_reordering(self):
        from adv_generator.v2_init import (
            ReferenceBank, pair_coins, uniform_start,
        )
        bank = ReferenceBank(torch.arange(1000).view(10, 100), torch.randn(10, 100, 3, 2, 2),
                             self.settings)
        ids = [34, 135, 530, 967]
        labels = torch.tensor([0, 1, 5, 9])
        x = torch.empty(4, 3, 2, 2)
        rng = torch.random.get_rng_state()
        start = uniform_start(x, ids, 3407, EPS)
        noise, rows = bank.starts(labels, ids, 3407, "cpu")
        pair_coins(ids, 3407, "cpu")
        other, other_rows = bank.starts(labels.flip(0), ids[::-1], 3407, "cpu")
        self.assertTrue(torch.equal(rows, other_rows.flip(0)))
        for key in noise:
            self.assertTrue(torch.equal(noise[key], other[key].flip(0)))
        self.assertTrue(torch.equal(start[1:3], uniform_start(x[1:3], ids[1:3], 3407, EPS)))
        self.assertFalse(torch.equal(start, uniform_start(x, ids, 3408, EPS)))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_signed_actual_fgsm(self):
        from adv_generator.v2_init import fgsm_deltas
        model = nn.Sequential(nn.Flatten(), nn.Linear(2, 10, bias=False)).requires_grad_(False)
        model[1].weight.zero_()
        model[1].weight[0] = torch.tensor([-1., 1.])
        x = torch.full((10, 1, 1, 2), 0.5)
        x[1, 0, 0] = torch.tensor([0., 1.])
        y, ids = torch.arange(10), torch.arange(10).reshape(10, 1)
        d = fgsm_deltas(model, [(x, y, ids.flatten())], "cpu", EPS, ids)
        torch.testing.assert_close(d[0].flatten(), torch.tensor([EPS, -EPS]))
        self.assertFalse(d[1].any())
        torch.testing.assert_close(d[2].flatten(), torch.tensor([-EPS, EPS]))
        self.assertTrue(model.training)


class StatisticsTests(unittest.TestCase):
    def test_g_denominator_and_empty(self):
        from v2_metrics import REGIONS, region_rows
        # 10 张中原图正确 8 张，全图还正确的 6 张，局部两侧错 2 张和 1 张且有重合。
        ok = torch.arange(10) < 8
        full = (torch.arange(10) < 6) | (torch.arange(10) == 9)
        data = dict(clean_ok=ok, I0={"ok": full[:, None]})
        for name in REGIONS:
            data[name] = dict(ok_a=torch.ones(10, dtype=torch.bool),
                              ok_b=torch.ones(10, dtype=torch.bool), ce_a=torch.arange(10.),
                              ce_b=torch.arange(10.) + 1, energy_a=torch.arange(10.),
                              energy_b=torch.arange(10.) * 3, rms_a_255=torch.ones(10),
                              rms_b_255=torch.ones(10), fallback=torch.zeros(10, dtype=torch.bool))
        data["S3"]["ok_a"][[0, 1, 7, 9]] = False
        data["S3"]["ok_b"][1] = False
        data["S1"]["ok_a"][[1, 3]] = False
        rows, pairs = region_rows(data, "probe", 3407, 10)
        row = rows[-1]
        self.assertEqual((row["g_n"], row["extra_errors"], row["q"]), (6, 2, 2 / 6))
        self.assertEqual((row["worst_ce_g"], row["imbalance"], row["zero_energy_n"]), (3.5, 0.5, 1))
        self.assertEqual((pairs[0]["added_errors"], pairs[0]["removed_errors"]), (1, 1))
        self.assertAlmostEqual(pairs[1]["delta_error_rate"], 2 / 6)
        data["clean_ok"].zero_()
        rows, pairs = region_rows(data, "probe", 3407, 10)
        self.assertTrue(all(r["q"] is None and r["worst_ce_g"] is None for r in rows))
        self.assertIsNone(pairs[0]["delta_error_rate"])

    def test_conditional_ce_and_counts(self):
        from v2_metrics import INIT, init_rows
        data = dict(clean_ok=torch.tensor([True, True, False]), label=torch.tensor([1, 1, 4]))
        for name in INIT:
            ones = torch.ones(3, 1)
            data[name] = dict(ok=ones.bool(), ce=ones.clone(), linf_255=ones, saturation=ones,
                              raw_rms_255=ones[:, 0], rms_255=ones)
        data["I3"]["ce"][:, 0] = torch.tensor([1., 2., 90.])
        data["I3"]["ok"][[1, 2], 0] = False
        rows, pairs = init_rows(data, [10], "probe", 3407)
        self.assertEqual(rows[2]["asr"], 1 / 2)
        self.assertEqual(rows[2]["ce_clean_correct"], 1.5)
        self.assertEqual(rows[2]["ce_all"], 31.)
        self.assertEqual((pairs[0]["delta_ce"], pairs[0]["added_errors"]), (0.5, 1))
        self.assertIsNone(next(r for r in rows if r["class_id"] == 4)["asr"])
        self.assertIsNone(next(r for r in rows if r["class_id"] == 2)["max_linf_255"])

    def test_seed_summary_keeps_models_separate(self):
        from v2_metrics import across_seeds
        rows = [dict(seed=i, model=model, comparison="S3-S1", step=10, delta_error_rate=v)
                for model, values in (("probe", [0.1, -0.1, None]), ("teacher", [0.2, 0.2]))
                for i, v in enumerate(values)]
        a, b = list(across_seeds({"paired": rows}))
        self.assertEqual((a["mean"], a["valid_seeds"], a["positive_seeds"]), (0., 2, 1))
        self.assertAlmostEqual(a["sample_sd"], 0.02 ** 0.5)
        self.assertEqual((b["model"], b["mean"]), ("teacher", 0.2))


class SyntheticCifar:
    """按原索引惰性生成随机图，不读真实图片。模拟 50,000 项以测试完整划分。"""

    def __init__(self):
        from robust_cifar10 import CIFAR10_CLASSES
        self.classes = CIFAR10_CLASSES
        self.targets = [i % 10 for i in range(50000)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        x = torch.rand(3, 32, 32, generator=torch.Generator().manual_seed(i))
        return x, self.targets[i]


def synthetic_smoke(root, builder, batch_size=64):
    """只在临时目录使用随机权重和虚拟数据，走正式入口验证接口及结果文件。"""
    from unittest.mock import patch
    import diagnose_v2 as runner
    import robust_cifar10 as base
    torch.manual_seed(31415)
    for role, (method, epoch, _) in runner.EXPECTED.items():
        cfg = dict(method=method, seed=3407, eps=4, pgd_alpha=2, train_pgd_steps=10,
                   eval_pgd_steps=20, split_seed=3407, val_size=5000, batch_size=64, lr=0.0002)
        torch.save(dict(task="cifar10-classification", settings=cfg, epoch=epoch,
                        model=builder("cpu").state_dict()), root / (role + ".pt"))
    args = ["--device", "cpu", "--phase", "smoke", "--limit", "128", "--seed", "3407",
            "--batch-size", str(batch_size), "--data-root", str(root), "--output-parent", str(root),
            "--probe-checkpoint", str(root / "probe.pt"), "--teacher-checkpoint", str(root / "teacher.pt")]
    with patch.object(base, "build_model", builder), patch.object(runner, "cifar10",
                                                               return_value=SyntheticCifar()) as read:
        with patch("builtins.print"):
            folder = runner.main(args)
        if read.call_count != 1 or read.call_args.kwargs != {"train": True}:
            raise AssertionError("接口检查不应访问测试集")
    return folder


class InterfaceTests(unittest.TestCase):
    def test_synthetic_128_and_gates(self):
        import csv
        import json
        import tempfile
        from pathlib import Path
        import numpy as np
        import diagnose_v2 as runner
        previous = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, previous)
        # 批大小 51 强制产生尾批，同时检验按种子重放、两份权重加载和所有 CSV。
        with tempfile.TemporaryDirectory(prefix="pfd_v2_synthetic_") as tmp:
            root = Path(tmp)
            folder = synthetic_smoke(root, lambda device: tiny_model().to(device), batch_size=51)
            checks = json.loads((folder / "checks.json").read_text(encoding="utf-8"))
            meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(checks["status"], "passed")
            self.assertTrue(checks["replay"])
            self.assertEqual(checks["completed"][0]["n"], 128)
            self.assertEqual(len(meta["bank"]["rho_by_class"]), 10)
            self.assertEqual(meta["dataset"]["query_indices"], meta["dataset"]["val_indices"][:128])
            args = SimpleNamespace(smoke_dir=None, output_parent=root)
            self.assertEqual(runner.passed_smoke(args, checks["protocol_sha256"]), folder)
            with self.assertRaises(ValueError):
                runner.passed_smoke(args, "变更过的实验条件")
            with np.load(folder / "trajectory_probe_3407.npz") as a:
                self.assertEqual(a["contributions"].shape, (128, 10, 16))
                self.assertEqual(a["index"].tolist(), meta["dataset"]["query_indices"])

            def table(name):
                with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as f:
                    return list(csv.DictReader(f))

            self.assertEqual(len(table("init_steps")), 3 * 5 * 11)
            self.assertEqual(len(table("regions")), 3)
            self.assertEqual(len(table("paired")), 3 * 5 * 11 + 2)
            self.assertTrue(table("summary"))
            rows = table("paired_samples")
            self.assertEqual(len(rows), 128 * 6)
            report = (folder / "report.md").read_text(encoding="utf-8")
            self.assertIn("接口检查", report)
            self.assertIn("S3−S2", report)
            self.assertNotIn("同源复核", report)
            for j in range(0, len(rows), 6):
                i0, i2, i3, s1, s2, s3 = rows[j:j + 6]
                self.assertEqual(i2["ref_indices"], i3["ref_indices"])
                self.assertEqual(len(set(i2["ref_indices"].split())), 16)
                for s in (s1, s2, s3):
                    self.assertEqual(s["mask"].count("1"), 8)
                    self.assertEqual(s["ce_t10"], i0["ce_t10"])
                    self.assertEqual(s["full_ok"], i0["full_ok"])

    def test_miniature_frozen_loop(self):
        """只用合成图测试两模型×五种子控制流。正式入口仍固定 5,000 张和历史正确数。"""
        import csv
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import robust_cifar10 as base
        import diagnose_v2 as runner

        def builder(device):
            # 令小模型永远预测 0，提前知道任一验证前缀上的干净正确数。
            net = tiny_model().to(device)
            net[-1].weight.zero_()
            net[-1].bias.zero_()
            return net

        self.addCleanup(torch.use_deterministic_algorithms,
                        torch.are_deterministic_algorithms_enabled())
        with tempfile.TemporaryDirectory(prefix="pfd_v2_synthetic_loop_") as tmp:
            root = Path(tmp)
            smoke = synthetic_smoke(root, builder)
            args, plan = runner.parse_args([
                "--phase", "frozen", "--device", "cpu", "--output-parent", str(root),
                "--data-root", str(root), "--probe-checkpoint", str(root / "probe.pt"),
                "--teacher-checkpoint", str(root / "teacher.pt")])
            # 测试内部缩短循环。绝不生成或复用外部真实实验的通过记录。
            # 与真实运行一样保留完整的 128 张检查前缀，另加一张验证尾批。
            args.limit = 129
            val = json.loads((smoke / "manifest.json").read_text(encoding="utf-8"))["dataset"]
            n = sum(i % 10 == 0 for i in val["val_indices"][:args.limit])
            expected = {k: (m, e, n) for k, (m, e, _) in runner.EXPECTED.items()}
            with patch.object(runner, "parse_args", return_value=(args, plan)), \
                    patch.object(base, "build_model", builder), \
                    patch.object(runner, "cifar10", return_value=SyntheticCifar()), \
                    patch.object(runner, "EXPECTED", expected), patch("builtins.print"):
                folder = runner.main([])
            self.assertNotEqual(smoke, folder)
            check = json.loads((folder / "checks.json").read_text(encoding="utf-8"))
            self.assertEqual(len(check["completed"]), 10)
            self.assertEqual(Path(check["smoke_dir"]), smoke)
            self.assertIsNone(check["replay"])
            with (folder / "regions.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 30)
            self.assertTrue(all(float(r["fallback_rate"]) == 1 for r in rows if r["method"] == "S3"))
            self.assertEqual(len(list(folder.glob("trajectory_*.npz"))), 10)
            self.assertIn("同源复核", (folder / "report.md").read_text(encoding="utf-8"))

    def test_protocol_and_wrong_checkpoint(self):
        import diagnose_v2 as runner
        args, plan = runner.parse_args(["--phase", "frozen"])
        self.assertEqual((args.limit, args.seeds, args.targets),
                         (5000, [3407, 3408, 3409, 3410, 3411], ["probe", "teacher"]))
        with self.assertRaisesRegex(ValueError, "split_seed"):
            runner.verify_checkpoint("probe", dict(epoch=5, settings={"split_seed": 2}), plan)
        plan["phases"]["frozen"]["split"] = "test"
        with self.assertRaises(ValueError):
            runner.validate_plan(plan)


if __name__ == "__main__":
    unittest.main()
