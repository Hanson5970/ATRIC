#!/usr/bin/env python3
"""
generate_fgsm_torchattacks.py

使用 torchattacks 的 FGSM 批量生成对抗样本并保存（ImageFolder 输入）。

示例：
python generate_fgsm_torchattacks.py \
  --data-root /home/liangzhenghao/PFD-master/data/cifar10/train \
  --out-root  /home/liangzhenghao/PFD-master/data/cifar10/pt_advs/FGSM/eps4 \
  --eps 4 --eps-scale pixel \
  --batch-size 64 \
  --model-checkpoint /home/liangzhenghao/PFD-master/checkpoints/cifar10_resnet18.pth \
  --device cuda

说明：
- --eps 与 --eps-scale:
    * --eps 4 --eps-scale pixel -> eps_pixel = 4/255
    * --eps 0.0314 --eps-scale fraction -> eps_pixel = 0.0314
- 默认脚本会在模型内部做 CIFAR 的 normalize（mean/std），以保证你传入的 eps 是原始像素尺度（0..1）。
- 若你的模型在训练时没有 normalize，请加 --no-normalize。
"""

import argparse
import os
from pathlib import Path
import csv
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from PIL import Image
import numpy as np

# try import torchattacks and give clear error if not present
try:
    import torchattacks
except Exception as e:
    raise ImportError("请先安装 torchattacks：pip install torchattacks") from e

# CIFAR mean/std
CIFAR_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR_STD  = [0.2470, 0.2435, 0.2616]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/home/liangzhenghao/PFD-master/data/cifar10/train", type=str, help="ImageFolder 格式训练集根目录")
    p.add_argument("--out-root",default="/home/liangzhenghao/PFD-master/data/cifar10/pt_advs/FGSM/eps4", type=str, help="对抗样本保存目录（按类子目录保存）")
    p.add_argument("--eps", default=4, type=float, help="扰动值（整数像素或小数）")
    p.add_argument("--eps-scale", choices=["pixel","fraction"], default="pixel",
                   help="pixel 表示传入整数如 4 -> 4/255；fraction 表示直接传 0.0314（[0,1]）")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda" )
    p.add_argument("--model-checkpoint", type=str, default=None, help="可选：你的模型 checkpoint")
    p.add_argument("--no-normalize", action="store_true",
                   help="如果你的模型在训练/推理时没有做 normalize，则加此参数")
    p.add_argument("--save-pt", action="store_true", help="同时保存 .pt 张量（可选）")
    p.add_argument("--max-samples", type=int, default=None, help="限制生成样本数（调试用）")
    return p.parse_args()

class NormalizedModel(nn.Module):
    """
    Wrapper: 在 forward 里先做 normalize，然后调用 base_model。
    这样我们在外部传入的是原始 0..1 的图像，eps 也以 0..1（像素尺度）理解。
    """
    def __init__(self, base_model, mean=CIFAR_MEAN, std=CIFAR_STD, do_normalize=True):
        super().__init__()
        self.base = base_model
        self.do_normalize = do_normalize
        if do_normalize:
            mean_t = torch.tensor(mean).view(1,3,1,1)
            std_t  = torch.tensor(std).view(1,3,1,1)
            # register buffers so they are moved with .to(device)
            self.register_buffer("mean", mean_t)
            self.register_buffer("std", std_t)

    def forward(self, x):
        if self.do_normalize:
            x = (x - self.mean) / self.std
        return self.base(x)

def load_model(num_classes=10, checkpoint_path=None, device="cpu"):
    # 默认使用 resnet18 pretrained 并替换 fc
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device)
        # 支持多种 checkpoint 格式
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt
        # strip module. 前缀
        new_state = {}
        if isinstance(state, dict):
            for k,v in state.items():
                new_key = k.replace("module.", "") if isinstance(k, str) and k.startswith("module.") else k
                new_state[new_key] = v
            model.load_state_dict(new_state, strict=False)
            print("Loaded checkpoint into model:", checkpoint_path)
        else:
            # unexpected format
            print("checkpoint format unexpected, skipping load:", checkpoint_path)
    else:
        print("No checkpoint provided — using pretrained resnet18 with replaced fc (may not match your trained model).")

    model.eval()
    return model

def save_tensor_png(tensor, out_path):
    # tensor: C,H,W in 0..1
    arr = (tensor.cpu().numpy() * 255.0).astype(np.uint8)
    if arr.shape[0] == 3:
        arr = np.transpose(arr, (1,2,0))
    img = Image.fromarray(arr)
    img.save(out_path)

def main():
    args = parse_args()
    device = torch.device(args.device)

    # interpret eps
    if args.eps_scale == "pixel":
        eps_pixel = float(args.eps) / 255.0
    else:
        eps_pixel = float(args.eps)

    # dataloader: only ToTensor (we want 0..1 tensors to be fed to attack)
    to_tensor = transforms.ToTensor()
    dataset = datasets.ImageFolder(root=args.data_root, transform=to_tensor)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size,
                                             shuffle=False, num_workers=args.num_workers, pin_memory=True)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    meta_csv_path = out_root / "metadata.csv"
    csv_file = open(meta_csv_path, mode="w", newline='', encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["original_path", "label_index", "label_name", "adv_path", "eps_pixel"])

    # load base model and wrap (so wrapper will normalize if needed)
    base_model = load_model(num_classes=len(dataset.classes), checkpoint_path=args.model_checkpoint, device=device)
    wrapped_model = NormalizedModel(base_model, do_normalize=(not args.no_normalize)).to(device)
    wrapped_model.eval()

    # create torchattacks FGSM attacker
    # torchattacks expects eps in the same scale as inputs (we supply 0..1 images), so eps_pixel is correct.
    atk = torchattacks.FGSM(wrapped_model, eps=eps_pixel)

    # iterate and generate
    total = 0
    pbar = tqdm(dataloader, desc="FGSM gen", unit="batch")
    class_names = dataset.classes


    for batch_imgs, batch_labels in pbar:
        if args.max_samples is not None and total >= args.max_samples:
            break

        batch_imgs = batch_imgs.to(device)
        batch_labels = batch_labels.to(device)
        batch_imgs.requires_grad = True  # ✅ 关键行

        # generate advs (torchattacks returns tensor on same device)
        with torch.enable_grad():
            advs = atk(batch_imgs, batch_labels)  # advs in 0..1

        bs = advs.size(0)
        for i in range(bs):
            if args.max_samples is not None and total >= args.max_samples:
                break
            orig_path, label_idx = dataset.samples[total]  # ImageFolder samples order
            label_name = class_names[label_idx]
            

            class_out = out_root / label_name
            class_out.mkdir(parents=True, exist_ok=True)

            eps_display = args.eps if args.eps_scale == "pixel" else "{:.6f}".format(args.eps)
            adv_name = f"{Path(orig_path).stem}.png"
            adv_path = class_out / adv_name
            # print(adv_path)

            save_tensor_png(advs[i].cpu(), adv_path)
            if args.save_pt:
                pt_path = class_out / f"{Path(orig_path).stem}_adv_eps{eps_display}.pt"
                torch.save(advs[i].cpu(), pt_path)

            # label_idx may be Tensor or int
            label_int = label_idx.item() if hasattr(label_idx, "item") else int(label_idx)
            csv_writer.writerow([orig_path, label_int, label_name, str(adv_path), eps_pixel])
            total += 1

        pbar.set_postfix({"generated": total})

    csv_file.close()
    print(f"Done. Generated {total} adv samples -> {out_root}")
    print(f"Metadata saved to {meta_csv_path}")

if __name__ == "__main__":
    main()
