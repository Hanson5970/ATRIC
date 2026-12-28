"""A1–C2 采样规则检查。无需数据集、模型权重或 GPU。"""

import unittest

import torch

from adv_generator.conditional_pfd import (
    balanced_indices, conditional_candidates, confusion_vectors, local_sample, select_neighbors,
)


class ConditionalTests(unittest.TestCase):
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
