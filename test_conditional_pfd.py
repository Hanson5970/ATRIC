"""A1–C2 采样规则检查。无需数据集、模型权重或 GPU。"""

import unittest

import torch

from adv_generator.conditional_pfd import (
    balanced_indices, conditional_candidates, confusion_vectors, local_sample, select_neighbors,
)


class ConditionalTests(unittest.TestCase):
    def test_feedback_selection_and_batchnorm(self):
        from train_conditional import select_hard

        # 两张图的真实标签不同，最大损失位置应分别为 1 和 0。
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.BatchNorm1d(2),
                                    torch.nn.Dropout(.5)).train()
        pool = torch.tensor([[[1., 0.], [0., 1.]], [[1., 0.], [0., 1.]]]).view(2, 2, 2, 1, 1)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        picked = select_hard(model, pool, torch.tensor([0, 1]), batch_size=3)
        torch.testing.assert_close(picked, pool[[0, 1], [1, 0]])
        self.assertTrue(all(layer.training for layer in model.modules()))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))
        self.assertFalse(picked.requires_grad)

    def test_feedback_paired_pool(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from train_conditional import FeedbackBatches

        args = SimpleNamespace(seed=3407, device="cpu", k=3, eps=4., scale=1., count=4, batch_size=4)
        refs = torch.arange(16)
        bank = (torch.linspace(-.01, .01, 16).view(16, 1, 1, 1), refs, refs.view(2, 8), None)
        random, hard = [FeedbackBatches(args, m, None, None, bank, None)
                        for m in ("B2-Random", "B2-Hard")]
        for obj in (random, hard):
            obj.count, obj.total = 0, torch.zeros(2)
        x, idx = torch.full((2, 1, 1, 1), .5), torch.tensor([2, 11])
        with patch("train_conditional.select_hard", side_effect=lambda m, pool, y, n: pool[:, 0]) as pick:
            for _ in range(3):
                chosen = random.augment(x, idx // 8, idx)
                hard.augment(x, idx // 8, idx)
                pool = pick.call_args.args[1]
                # 随机分支的每张结果都应来自同批 Hard 候选。
                self.assertTrue((pool == chosen[:, None]).flatten(2).all(2).any(1).all())
                self.assertLessEqual((pool - x[:, None]).abs().max().item(), 4 / 255 + 1e-6)

    def test_fixed_random_references(self):
        from types import SimpleNamespace
        from train_conditional import MixedBatches

        args = SimpleNamespace(seed=3407, device="cpu", k=3, eps=4., scale=1.)
        refs = torch.arange(16)
        deltas = torch.linspace(-.01, .01, 16).reshape(16, 1, 1, 1)
        bank = (deltas, refs, refs.reshape(2, 8), torch.full((16, 3), -1))

        def make_batches(method):
            batches = MixedBatches(args, method, None, None, bank)
            batches.count, batches.total = 0, torch.zeros(2)
            return batches

        fixed, fresh = make_batches("B2-fixed"), make_batches("B2")
        idx = torch.tensor([2, 11])
        x = torch.full((2, 1, 1, 1), .5)
        first = fixed.augment(x, idx // 8, idx)
        self.assertTrue(torch.equal(first, fresh.augment(x, idx // 8, idx)))
        cached = fixed.fixed_rows[idx].clone()
        self.assertTrue((cached != idx[:, None]).all())
        self.assertTrue((cached // 8 == idx[:, None] // 8).all())
        # 换序后仍跟随原图，系数继续更新。迟到的新图也应和 B2 首次抽取一致。
        rev = idx.flip(0)
        second = fixed.augment(x, rev // 8, rev)
        fresh.augment(x, rev // 8, rev)
        self.assertTrue(torch.equal(cached, fixed.fixed_rows[idx]))
        self.assertFalse(torch.equal(first, second.flip(0)))
        late = torch.tensor([5, 13])
        self.assertTrue(torch.equal(fixed.augment(x, late // 8, late),
                                    fresh.augment(x, late // 8, late)))
        self.assertTrue((bank[-1] == -1).all())

    def test_balanced_training_only(self):
        targets = torch.arange(10).repeat(6)
        train = list(range(10, 60))
        indices = balanced_indices(targets, train, 3, 3407)
        self.assertEqual(indices, balanced_indices(targets, train, 3, 3407))
        self.assertEqual(len(set(indices)), 30)
        self.assertTrue(set(indices).issubset(train))
        self.assertEqual(targets[indices].bincount().tolist(), [3] * 10)
        with self.assertRaises(ValueError):
            balanced_indices(targets, train, 6, 3407)

    def test_mask_true_label_before_softmax(self):
        logits = torch.tensor([[1200., 1., 2.], [-1200., 1., 2.]])
        q = confusion_vectors(logits, torch.tensor([0, 0]), 1.)
        torch.testing.assert_close(q[0], q[1])
        self.assertEqual(q[0, 0].item(), 0.)
        self.assertAlmostEqual(q[0].norm().item(), 1.)
        self.assertAlmostEqual((q[0, 2] / q[0, 1]).item(), 2.71828183)

    def test_neighbors(self):
        scores = torch.tensor([[.2, .4, .3, .8, .7, .9], [.6, .8, .7, .2, .4, .1]])
        labels = torch.tensor([0, 1])
        ref = torch.tensor([0, 0, 0, 1, 1, 1])
        groups = select_neighbors(scores, labels, ref, 2, torch.Generator().manual_seed(54))
        self.assertEqual(groups["C"].tolist(), [[1, 2], [4, 3]])
        for name in ("B", "C"):
            self.assertTrue(ref[groups[name]].eq(labels[:, None]).all())
        for indices in groups.values():
            self.assertTrue(indices[:, 0].ne(indices[:, 1]).all())

    def test_exact_local_covariance(self):
        # 用成对正负基向量构造均值为零、协方差为 I 的系数，避免概率性误差。
        x = torch.tensor([[1., -1.], [-2., 0.], [1., 4.]])
        coef = torch.cat([torch.eye(3), -torch.eye(3)]) * (3 ** .5)
        draws = local_sample(x.reshape(1, 3, 1, 1, 2).expand(6, -1, -1, -1, -1), coef, .5)
        draws = draws.reshape(6, 2)
        torch.testing.assert_close(draws.mean(0), x.mean(0))
        torch.testing.assert_close(torch.cov(draws.T, correction=0), .25 * torch.cov(x.T, correction=0))

    def test_budget_and_replay(self):
        x = torch.tensor([0., .5, 1.]).reshape(1, 3, 1, 1)
        bank = torch.tensor([-.1, .1, .4]).reshape(3, 1, 1, 1).expand(-1, 3, -1, -1)
        groups = {key: torch.tensor([[0, 1]]) for key in ("A", "B", "C")}
        result = conditional_candidates(x, bank, groups, .1, 4., torch.Generator().manual_seed(32))
        self.assertEqual(set(result), {"A1", "A2", "B1", "B2", "C1", "C2"})
        for name, candidate in result.items():
            torch.testing.assert_close(candidate, result["A" + name[1]])
            self.assertTrue(candidate.ge(0).all() and candidate.le(1).all())
            self.assertLessEqual((candidate - x).abs().max().item(), .100001)
        self.assertAlmostEqual((result["A1"] - x).abs().max().item(), .1)


if __name__ == "__main__":
    unittest.main()
