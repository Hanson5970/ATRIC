"""CIFAR-10 上的论文式空间掩膜，使用冻结的显著性网络与干净分类器。"""

import torch
from torch.nn import functional as F
from torchvision.transforms.functional import normalize

from BASNet.model import BASNet


def unit_range(maps):
    # 逐图归一化，常数热图映射为全零，避免一张图影响整个批次。
    shifted = maps - maps.amin(dim=(2, 3), keepdim=True)
    return shifted / shifted.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)


class SparseMask:
    def __init__(self, classifier, basnet_weights, device):
        self.classifier = classifier.eval().requires_grad_(False)
        self.saliency = BASNet(3, 1, pretrained_backbone=False)
        weights = torch.load(basnet_weights, map_location="cpu", weights_only=True)
        self.saliency.load_state_dict(weights)
        self.saliency.to(device).eval().requires_grad_(False)
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device)
        self.sobel = torch.stack((sobel_x, sobel_x.T)).unsqueeze(1)
        self.reset_stats()

    def reset_stats(self):
        self.pixels = 0
        self.coverage = torch.zeros(3, device=self.sobel.device, dtype=torch.long)

    def stats(self):
        # 以全图像素为分母，单列 Grad-CAM 在显著图以外实际新增的边缘像素。
        values = (self.coverage / max(1, self.pixels)).tolist()
        return dict(saliency_fraction=values[0], cam_added_fraction=values[1],
                    spatial_mask_fraction=values[2])

    @torch.enable_grad()
    def grad_cam(self, images):
        # 32×32 输入在 Xception 末层只剩 1×1，取 block2 的 4×4 特征保留空间信息。
        features = []
        layer = self.classifier[1].xception_rgb.model.block2
        hook = layer.register_forward_hook(lambda module, inputs, output: features.append(output))
        try:
            logits = self.classifier(images.detach().requires_grad_(True))
        finally:
            hook.remove()
        scores = logits.max(dim=1).values
        gradient, = torch.autograd.grad(scores.sum(), features[0])
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * features[0].detach()).sum(dim=1, keepdim=True).relu()
        return F.interpolate(unit_range(cam), images.shape[-2:], mode="bilinear", align_corners=False)

    @torch.no_grad()
    def __call__(self, images):
        # BASNet 使用 256×256 输入，分小批推理以控制训练显存占用。
        saliency_maps = []
        for batch in images.split(4):
            scaled = batch / batch.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
            resized = F.interpolate(scaled, (256, 256), mode="bilinear", align_corners=False)
            inputs = normalize(resized, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
            saliency = unit_range(self.saliency(inputs)[0])
            saliency_maps.append(F.interpolate(saliency, images.shape[-2:], mode="area"))
        salient = (torch.cat(saliency_maps) * 255).round() > 0
        important = self.grad_cam(images) > 125 / 255

        # 对 RGB 各通道计算 Sobel，再对通道取平均，最终三个通道共享一张掩膜。
        channels = images.reshape(-1, 1, *images.shape[-2:]) * 255
        gradients = F.conv2d(F.pad(channels, (1, 1, 1, 1), mode="reflect"), self.sobel)
        strength = gradients.abs().sum(dim=1).reshape_as(images).mean(dim=1, keepdim=True)
        mask = (salient | important) & (strength > 100)
        self.pixels += mask.numel()
        self.coverage += torch.stack((salient.sum(), (mask & ~salient).sum(), mask.sum()))
        return mask
