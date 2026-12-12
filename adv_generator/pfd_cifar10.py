import math

import torch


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

    def __init__(self, parameters, device):
        self.mean = parameters["mean"].to(device)
        self.factor = parameters["covariance_factor"].to(device)
        self.device = device
        self.dimension = self.mean.numel()

    @torch.no_grad()
    def __call__(self, images, eps, *, generator=None):
        n = len(images)
        d = self.dimension
        mean_scale = torch.empty((), device=self.device).uniform_(-3.0, 3.0, generator=generator)
        perturbed_mean = self.mean + mean_scale * torch.randn(d, device=self.device, generator=generator)
        cov_scale = torch.empty((), device=self.device).uniform_(0.0, 0.005, generator=generator)
        cov_noise = torch.randn(d, d, device=self.device, generator=generator)

        # 独立高斯项相加，得到 BᵀB + 0.0001 I + β GGᵀ 的协方差。
        # 这与直接构造该协方差后采样等价，且避免每个批次做矩阵分解。
        noise = torch.randn(n, len(self.factor), device=self.device, generator=generator) @ self.factor
        noise += math.sqrt(0.0001) * torch.randn(n, d, device=self.device, generator=generator)
        noise += cov_scale.sqrt() * (torch.randn(n, d, device=self.device, generator=generator) @ cov_noise.T)
        noise += perturbed_mean
        noise *= torch.randint(-1, 2, noise.shape, device=self.device, generator=generator)

        # 保留负扰动，避免旧路径转换成 uint8 时发生回绕。
        delta = noise.reshape_as(images).div_(255).clamp_(-eps, eps)
        return (images + delta).clamp_(0, 1)
