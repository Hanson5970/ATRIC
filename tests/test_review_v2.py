"""只用合成数据检验补充复核。默认快速测试仅依赖 NumPy。

设置 PFD_REVIEW_FULL=1 另跑 30 万行，使用原项目写出函数，临时目录自动清理。
"""

import csv
import json
import os
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import review_v2 as rv


def toy():
    """6 张原图判对，最后一张故意原图判错。每行对应一个种子。"""
    t = {"clean": np.tile(np.array([[0, 1, 1]] * 3 + [[1, 1, 1]] * 3 + [[2, 0, 1]]), (5, 1, 1)).astype(float)}
    for name in rv.STARTS:
        t[name] = np.ones((5, 7, 2))
    t["I0"][:, :, 1] = 3
    t["I0"][:, [0, 1, 2, 6], 0] = 0
    for m in rv.REGIONS:
        t[m] = np.ones((5, 7, 6))
        t[m][:, :, :2] = t["I0"]
        t[m][:, :, 4:] = 2
    return t


class ReviewTests(unittest.TestCase):
    def test_class_bound_after_seed_mean(self):
        t = toy()
        # 类 0 在三个种子偏 I3、另两个偏 I2。类 1 一直偏 I2。
        t["I3"][:3, 0, 0] = 0
        t["I2"][3:, 0, 0] = 0
        t["I2"][:, 3, 0] = 0
        t["I3"][:, 6, 0] = 0
        t["I3"][:, 0, 1] = 1.3
        o = defaultdict(list)
        rv.init_checks("probe", t, [0.1] * 10, o)
        a, b = o["A1_classes"][0], o["A1_bound"][0]
        self.assertAlmostEqual(a["delta_ce"], 0.1)
        self.assertEqual(a["asr_signs"], "+++--")
        self.assertAlmostEqual(a["delta_asr_pp"], 100 / 15)
        self.assertAlmostEqual(b["fixed_errors"], 1.4)
        self.assertAlmostEqual(b["oracle_errors"], 1.6)
        self.assertAlmostEqual(b["gain_images"], 0.2)
        self.assertAlmostEqual(b["gain_all_pp"], 20 / 7)
        self.assertAlmostEqual(b["gain_clean_pp"], 20 / 6)
        self.assertIsNone(o["A1_classes"][2]["delta_ce"])

    def test_tied_ranks_and_undefined(self):
        self.assertAlmostEqual(rv.correlate([1, 1, 4], [7, 7, 3])[1], -1)
        self.assertEqual(rv.correlate([1, 1], [1, 3]), (None, None))

    def test_twenty_ordered_pairs_set_oracle(self):
        # 直接用 Python 集合逐行验算，避免与生产代码共享布尔运算。
        errors = {"I0": [{0}, {1, 4}, {1}, {3}, {4, 5}], "I2": [{1, 2}] * 5, "I3": [{2, 3, 5, 6}] * 5}
        clean = set(range(6))
        bad = {
            m: np.array([[i in s and i in clean for i in range(7)] for s in groups])
            for m, groups in errors.items()
        }
        o = defaultdict(list)
        rv.restart_checks("probe", np.arange(7) < 6, bad, o)
        self.assertEqual(len(o["A2_pairs"]), 60)
        pairs = set()
        for r in o["A2_pairs"]:
            j, k = [rv.SEEDS.index(r[key]) for key in ("first_seed", "second_seed")]
            self.assertNotEqual(j, k)
            pairs.add((j, k))
            first = errors["I0"][j]
            union = first | (errors[r["second"]][k] & clean)
            self.assertEqual(r["union"], len(union))
            self.assertEqual(r["added"], len(union - first))
            for ctrl in ["I0", "I2"]:
                base = first | errors[ctrl][k]
                self.assertEqual(r["net_vs_" + ctrl], len(union) - len(base))
                self.assertEqual(r["gain_vs_" + ctrl], len(union - base))
                self.assertEqual(r["lost_vs_" + ctrl], len(base - union))
        self.assertEqual(len(pairs), 20)
        self.assertEqual([r["pairs"] for r in o["A2_summary"] if r["first_seed"] == "ALL"], [20] * 3)

    def test_local_direction_and_identity(self):
        t = toy()
        t["S3"][:, [0, 1, 6], 2] = 0
        t["S3"][:, 1, 3] = 0
        t["S3"][:, :, 4:] = [4, 1]
        t["S2"][:, :, 4:] = [1, 4]
        o = defaultdict(list)
        g, h = rv.region_checks("probe", t, o)
        self.assertTrue(np.all(g.sum(1) == 3) and np.all(h.sum(1) == 3))
        r = next(r for r in o["B_summary"] if r["subset"] == "H" and r["method"] == "S3")
        self.assertEqual(
            (r["any_n"], r["a_n"], r["b_n"], r["only_a"], r["only_b"], r["both"]), (2, 2, 1, 1, 0, 1)
        )
        self.assertAlmostEqual(r["direction_pp"], 100 / 3)
        self.assertEqual((r["D"], r["abs_D"], r["J"], r["worst_ce"]), (3, 3, -1, 4))
        c = {r["comparison"]: r for r in o["B_contrast_summary"] if r["subset"] == "H"}
        self.assertEqual(c["S3-S2"]["delta_worst"], 0)
        self.assertEqual(c["S3-S2"]["delta_D"], 6)
        self.assertEqual((c["S3-S1"]["gap_term"], c["S3-S1"]["j_term"]), (1.5, 0.5))

    def test_empty_set_and_absolute_before_mean(self):
        t = toy()
        t["I0"][:, :, 0] = 1
        t["S3"][:, :3, 4:] = [3, 1]
        t["S3"][:, 3:6, 4:] = [1, 3]
        o = defaultdict(list)
        rv.region_checks("probe", t, o)
        g, h = [r for r in o["B_summary"] if r["method"] == "S3"]
        self.assertEqual((g["D"], g["abs_D"]), (0, 2))
        self.assertIsNone(h["any_pct"])
        self.assertEqual(h["valid_seeds"], 0)

    def test_npz_sort_zero_and_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            t = toy()
            o, notes = defaultdict(list), []
            ids = list(range(7))
            curve = np.zeros((7, 10, 16))
            curve[:6, 0, 0] = np.arange(5, -1, -1)
            curve[:6, 5, 1] = np.arange(6)

            def save(index):
                np.savez(
                    folder / "trajectory_probe_3407.npz",
                    index=index,
                    label=t["clean"][0, ::-1, 0],
                    contributions=curve[::-1],
                )

            save(ids[::-1])
            masks = rv.region_checks("probe", t, o)
            rv.trace_checks(folder, "probe", ids, t, masks, o, notes)
            q = o["B3_quantiles"][0]
            self.assertEqual(len(notes), 4)
            self.assertEqual((q["valid_n"], q["zero_total"], q["zero_late"]), (6, 1, 1))
            self.assertEqual((q["p10_pct"], q["p50_pct"], q["p90_pct"]), (10, 50, 90))
            self.assertIsNone(o["B3_samples"][-1]["late_pct"])
            save(ids)
            with self.assertRaises(ValueError):
                rv.trace_checks(folder, "probe", ids, t, masks, o, notes)

    def test_shuffled_rows_duplicates_missing_and_bad_ce(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "input.csv"
            header = "model seed index method label clean_ok clean_ce full_ok ok_t10 ce_t10 ok_a ok_b ce_a ce_b".split()
            rows = [
                ["probe", s, i, m, 1, True, 1, True, True, 2, True, False, 1, 3]
                for s in rv.SEEDS
                for i in (2, 9)
                for m in rv.STARTS + rv.REGIONS
            ]
            np.random.default_rng(11).shuffle(rows)

            def read(values):
                with f.open("w", encoding="utf-8", newline="") as fp:
                    csv.writer(fp).writerows([header] + values)
                return rv.arrays(rv.load_samples(f, {})["probe"])

            self.assertEqual(read(rows)[0], [2, 9])
            with self.assertRaises(ValueError):
                read(rows[:-1])
            with self.assertRaises(ValueError):
                read(rows + rows[:1])
            local = next(r for r in rows if r[3] == "S3")
            for bad in [3, float("nan")]:
                local[9] = bad
                with self.assertRaises(ValueError):
                    read(rows)

    def test_wrong_stage_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "checks.json").write_text('{"phase":"smoke"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                rv.run(folder)
            with self.assertRaises(ValueError):
                rv.run(folder, folder / "sub")

    @unittest.skipUnless(os.environ.get("PFD_REVIEW_FULL") == "1", "按需运行原写出器 30 万行合成测试")
    def test_writer_full(self):
        """直接走 3b8d037 的 CSV/NPZ 写出器。既不调用 PGD，也不加载真实模型。"""
        import torch
        import diagnose_v2 as writer

        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix="synthetic_v2_review_") as tmp:
            folder = Path(tmp) / "synthetic"
            folder.mkdir()
            n = rv.N
            idx = torch.arange(n - 1, -1, -1)
            labels = idx % 10
            ref = torch.arange(5000, 6000).reshape(10, 100)
            cfg = json.loads(
                (Path(rv.__file__).parent / "configs/thesis_v2.json").read_text(encoding="utf-8")
            )
            meta = dict(
                plan=cfg,
                dataset=dict(classes=rv.CLASSES, val_indices=idx.tolist(), query_indices=idx.tolist()),
                bank=dict(
                    rho_by_class=[i / 100 for i in range(10)],
                    generation=ref[:, :64].tolist(),
                    calibration=ref[:, 64:].tolist(),
                ),
            )
            done = []
            tables = dict(paired=[], regions=[], init_steps=[])
            for model, c in rv.EXPECTED.items():
                for j, s in enumerate(rv.SEEDS):
                    x = dict(
                        index=idx,
                        label=labels,
                        clean_ok=idx < c,
                        clean_ce=torch.ones(n),
                        ref_ids=ref[labels, :16],
                        trace={"contributions": torch.ones(n, 10, 16)},
                    )
                    for k, m in enumerate(rv.STARTS):
                        ok = ((idx + j + k) % 7 != 0)[:, None].expand(n, 5)
                        x[m] = dict(
                            ok=ok,
                            ce=1.0 + (~ok).float(),
                            raw_rms_255=torch.ones(n),
                            rms_255=torch.ones(n, 5),
                            linf_255=torch.ones(n, 5),
                            saturation=torch.zeros(n, 5),
                        )
                    for k, m in enumerate(rv.REGIONS):
                        x[m] = dict(
                            ok_a=idx % 3 != k,
                            ok_b=idx % 5 != 0,
                            ce_a=torch.ones(n) * (2 + k / 2),
                            ce_b=torch.ones(n),
                            energy_a=torch.ones(n),
                            energy_b=torch.ones(n),
                            rms_a_255=torch.ones(n),
                            rms_b_255=torch.ones(n),
                            fallback=torch.zeros(n, dtype=torch.bool),
                            mask=torch.arange(16).expand(n, 16) < 8,
                        )
                    writer.output_seed(folder, x, model, s, [0, 1, 3, 5, 10], tables)
                    done.append(
                        dict(
                            model=model,
                            seed=s,
                            n=n,
                            clean_correct=c,
                            finite=True,
                            budget=True,
                            complementary=True,
                            energy_conserved=True,
                            model_unchanged=True,
                        )
                    )
            checks = dict(phase="frozen", status="passed", seeds=rv.SEEDS, completed=done, limit=n)
            for name, value in [("checks", checks), ("manifest", meta)]:
                (folder / (name + ".json")).write_text(json.dumps(value), encoding="utf-8")
            before = {p.name: rv.sha256(p) for p in folder.iterdir()}
            root, bundle = rv.run(folder)
            self.assertEqual(before, {p.name: rv.sha256(p) for p in folder.iterdir()})
            provenance = json.loads((root / "review.json").read_text(encoding="utf-8"))
            self.assertFalse(provenance["warnings"])
            with (folder / "paired_samples.csv").open(encoding="utf-8") as f:
                self.assertEqual(sum(1 for line in f), 300001)
            for name, count in {
                "A1_classes": 22,
                "A2_pairs": 120,
                "B_seeds": 60,
                "B_contrasts": 40,
                "B3_quantiles": 30,
                "B3_samples": 50000,
            }.items():
                self.assertEqual(provenance["rows"][name], count)
            with ZipFile(bundle) as z:
                self.assertIsNone(z.testzip())
                self.assertNotIn("B3_samples.csv", z.namelist())
                self.assertIn("report.md", z.namelist())
                self.assertNotIn("paired_samples.csv", z.namelist())
            with (root / "B3_quantiles.csv").open(encoding="utf-8") as fp:
                self.assertTrue(all(float(r["p50_pct"]) == 50 for r in csv.DictReader(fp)))


if __name__ == "__main__":
    unittest.main()
