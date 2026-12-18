import math

import torch


PFD_VARIANTS = ("original", "keep-sign", "fixed", "gaussian", "sparse")


class PFDSampler:
    """将 CIFAR-10 的 DIS 扰动采样移植到浮点 RGB 训练流水线。"""

    @staticmethod
    def fit(reference_deltas):
        # 输入为有符号的 CHW 扰动，先换回原实现使用的 0–255 像素单位。
        flat = reference_deltas.flatten(start_dim=1).mul(255)
        mean = flat.mean(dim=0)
        # BᵀB 等于经验协方差，保存因子便于直接采样。
        factor = (flat - mean) / math.sqrt(len(flat))
        return {"mean": mean.cpu(), "covariance_factor": factor.cpu()}

    def __init__(self, parameters, device, *, variant="original", spatial_mask=None):
        if variant not in PFD_VARIANTS:
            raise ValueError(f"未知的 PFD 实验组：{variant}")
        if (variant == "sparse") != (spatial_mask is not None):
            raise ValueError("只有 sparse 组需要提供空间掩膜生成器")
        self.variant = variant
        self.spatial_mask = spatial_mask
        self.mean = parameters["mean"].to(device)
        self.factor = parameters["covariance_factor"].to(device)
        self.device = device
        self.dimension = self.mean.numel()
        if variant == "gaussian":
            # E4 匹配 E1 在随机符号和截断前的平均二阶矩。
            # E[α²]=3，E[β]=0.0025，E[GGᵀ]=dI。截断后实际强度另行统计。
            moment = self.mean.square().mean() + self.factor.square().sum() / self.dimension
            self.gaussian_std = (moment + 0.0001 + 3.0 + 0.0025 * self.dimension).sqrt()
        self.reset_stats()

    def reset_stats(self):
        self.count = 0
        self.totals = torch.zeros(3, device=self.device, dtype=torch.float64)

    def stats(self):
        # 每一项都只对实际送入本分支的图像计数，包括掩膜全空的样本。
        values = (self.totals / max(self.count, 1)).tolist()
        return dict(pfd_count=self.count, pfd_linf_255=values[0], pfd_rms_255=values[1],
                    pfd_nonzero_fraction=values[2])

    def _sample(self, n, generator):
        d = self.dimension
        if self.variant == "gaussian":
            return self.gaussian_std * torch.randn(n, d, device=self.device, generator=generator)

        # E3 仅保留离线估计的均值与协方差，省去批次间的参数扰动。
        mean = self.mean
        if self.variant != "fixed":
            mean_scale = torch.empty((), device=self.device).uniform_(-3.0, 3.0, generator=generator)
            mean = mean + mean_scale * torch.randn(d, device=self.device, generator=generator)
            cov_scale = torch.empty((), device=self.device).uniform_(0.0, 0.005, generator=generator)
            cov_noise = torch.randn(d, d, device=self.device, generator=generator)

        # 独立高斯项相加，避免每个批次做协方差矩阵分解。
        noise = torch.randn(n, len(self.factor), device=self.device, generator=generator) @ self.factor
        noise += math.sqrt(0.0001) * torch.randn(n, d, device=self.device, generator=generator)
        if self.variant != "fixed":
            noise += cov_scale.sqrt() * (torch.randn(n, d, device=self.device, generator=generator) @ cov_noise.T)
        return noise + mean

    @torch.no_grad()
    def __call__(self, images, eps, *, generator=None):
        noise = self._sample(len(images), generator)
        signs = torch.randint(-1, 2, noise.shape, device=self.device, generator=generator)
        # E2 与 E1 共用随机置零位置，仅取消负号翻转。
        noise *= signs.abs() if self.variant == "keep-sign" else signs

        # 保留负扰动，避免旧路径转换成 uint8 时发生回绕。
        delta = noise.reshape_as(images).div_(255).clamp_(-eps, eps)
        if self.spatial_mask is not None:
            delta *= self.spatial_mask(images)
        augmented = (images + delta).clamp_(0, 1)
        actual = (augmented - images).flatten(1).mul_(255)
        self.count += len(images)
        self.totals += torch.stack((
            actual.abs().amax(dim=1).sum(),
            actual.square().mean(dim=1).sqrt().sum(),
            actual.ne(0).float().mean(dim=1).sum(),
        ))
        return augmented
