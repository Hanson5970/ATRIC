## Code for paper "Detecting Adversarial Data Using Perturbation Forgery". 

## CIFAR-10 鲁棒分类基线

`robust_cifar10.py` 使用 CIFAR-10 原始的 10 类标签和 32×32 RGB 图像。各训练方式共用
从头初始化的 Xception、十分类交叉熵和固定的数据划分。默认从官方训练集划出 5000 张作验证，
官方测试集只用于最终评估。新入口需要 PyTorch 1.13 或更新版本、匹配的 torchvision、
PyYAML 和 torchattacks 3.5.1。请在运行训练的 Python 环境中安装依赖。

在仓库根目录运行以下命令。数据已下载时可去掉第一条命令的 `--download`。
`--data-root` 指向包含 `cifar-10-batches-py` 的目录，默认是 `data`。
如果数据以 `train/<类别>/` 和 `test/<类别>/` 存放，所有命令都加上指向这两个目录的
父目录的参数，例如 `--data-root data/cifar10`，并省略 `--download`。

```powershell
python robust_cifar10.py train --method clean --download --output results/cifar10_clean
python robust_cifar10.py fit-distribution --checkpoint results/cifar10_clean/last.pt --output results/cifar10_fgsm_distribution.pt
python robust_cifar10.py train --method pfd --distribution results/cifar10_fgsm_distribution.pt --output results/cifar10_pfd
python robust_cifar10.py train --method pgd --output results/cifar10_pgd

python robust_cifar10.py evaluate --checkpoint results/cifar10_clean/best.pt
python robust_cifar10.py evaluate --checkpoint results/cifar10_pfd/best.pt
python robust_cifar10.py evaluate --checkpoint results/cifar10_pgd/best.pt
```

- `clean` 使用干净图像训练。`pfd` 先用干净模型对训练子集的 1000 张参考图像估计
  FGSM 扰动分布，训练时每张图以 0.5 的概率加入采样扰动。`pgd` 对整批训练图像
  使用标准 PGD 对抗训练。
- `pfd` 对应原 CIFAR-10 的 DIS 分布采样路径。它保留均值扰动、正半定协方差增量
  和随机符号缩放，在浮点域保留有符号的 RGB 扰动。每个批次共用一次分布采样，
  并将扰动约束在同一像素预算内。后续显著性实验可从这条采样路径扩展。
- `metrics.csv` 记录训练损失、验证集干净准确率及 FGSM、PGD 鲁棒准确率，准确率以
  小数保存。每种攻击都针对当前分类器评估，计算时以整个切分为分母，干净图已分类
  错误的样本按失败计。`best.pt` 按验证集 PGD 鲁棒准确率选择，`last.pt` 保存最后一轮。
- 比较三组时使用一致的 `--eps`、`--pgd-alpha`、`--eval-pgd-steps` 和数据划分。
  默认分别为 `4`、`2`、`20`，前两项以 `1/255` 为单位。改动 `--val-size`、
  `--split-seed` 或 `--eps` 时，分布拟合与训练须使用对应设置。运行目录用不同的
  `--output` 区分，防止覆盖已有结果。

### 等量 PGD 样本的混合训练

这组实验检验 PFD 样本能否补充在线 PGD 对抗训练。每个训练批次都对其中一半的图像
生成 PGD 样本。相同种子、数据和批大小下，两组在每个批次挑选相同的原图生成 PGD。
如果批大小为奇数，PGD 样本数向下取整。

| 训练模式 | 第一部分 | 剩余图像 |
|---|---|---|
| `pgd-clean` | 在线 PGD | 干净图像 |
| `pgd-pfd` | 在线 PGD | 从已有 PFD 分布采样增强 |

```powershell
python robust_cifar10.py train --method pgd-clean --output results/cifar10_pgd_clean
python robust_cifar10.py train --method pgd-pfd --distribution results/cifar10_fgsm_distribution.pt --output results/cifar10_pgd_pfd

python robust_cifar10.py evaluate --checkpoint results/cifar10_pgd_clean/best.pt --autoattack
python robust_cifar10.py evaluate --checkpoint results/cifar10_pgd_pfd/best.pt --autoattack
python robust_cifar10.py evaluate --checkpoint results/cifar10_pgd/best.pt --autoattack
```

- 两组使用相同的 `--seed`、`--split-seed`、`--val-size`、`--batch-size`、`--epochs`
  和 PGD 参数。使用目录版 CIFAR-10 时，每条命令都加相同的 `--data-root`。
- `pgd-pfd` 可复用上一轮的分布文件，前提是扰动预算和训练集划分相同。这一组沿用当前
  PFD 分布采样实现，仍未加入显著性掩膜。
- `--autoattack` 在最终测试时增加 torchattacks 的 AutoAttack standard（APGD-CE、
  APGD-T、FAB-T 和 Square）鲁棒准确率。模型仍按验证集 PGD 鲁棒准确率选权重。
  比较各组时，测试的预算、批大小与种子也应一致。整批 `pgd` 是性能参照，
  `pgd-clean` 是检验 PFD 增益的直接对照。

## Get Started
Our codebase accesses the datasets from `./data/` and checkpoints from `./results/checkpoints/` by default.
```
├── ...
├── data
│   
├── checkpoints
│   
├── results
│   
├── main.py
├── ...
```

### Dataset
We use official CIFAR10 and ImageNet100 datasets for training. 
All of the adversarial data are generated using [torchattacks](https://github.com/Harry24k/adversarial-attacks-pytorch).
The training and testing datasets are available [here](https://drive.google.com/drive/folders/1LNanBnj8_g34vhWl6ny8uWH48kG7HoCp?usp=sharing).
Download these datasets and unzip them in the ```/data``` folder.

Generate noise by gen_noise.py and extract distribution by gen_dist.py. You can directly download the distribution from [Baidu Disk](https://pan.baidu.com/s/11gzCNm6S3eqzBmSegk0JaQ?pwd=z433) or [Google Disk](https://drive.google.com/drive/folders/1MJ-st_Auw74irIy1hdk14dPk-n-CTnlH?usp=sharing). 
Put distributions under 'data/dist/'.

### Checkpoints
We offer checkpoints for testing. Download these checkpoints in the ```/checkpoints``` folder.

| Dataset | Attack | Checkpoints |
| --- | --- | --- |
| CIFAR-10 | Linf | [ckpt](https://drive.google.com/file/d/1h_WA_ox5yOtwR8got0IvxiCZUP_tWDR4/view?usp=sharing) |
| ImageNet100 | Linf | [ckpt](https://drive.google.com/file/d/1z6qO4ABCM8xNYuPq5XwZujmcev04Wxun/view?usp=sharing) |

# Train Detector
### Train detector against gradient-based adversarial attacks on CIFAR-10
python main.py \
--config configs/datasets/general/DIS_CIFAR10.yml \
configs/pipelines/train/DIS_train_CIFAR10.yml \
--force_merge True\
--preprocessor.name base

### Train detector against gradient-based adversarial attacks on ImageNet100
python main.py \
--config configs/datasets/general/DIS_ImageNet100.yml \
configs/pipelines/train/DIS_train_ImageNet100.yml \
--force_merge True\
--preprocessor.name ImageNet

# Test
### Test detector against gradient-based Linf adversarial attacks on CIFAR-10
python main.py \
--config configs/datasets/DIS_CIFAR10.yml \
configs/pipelines/test/DIS_test_CIFAR10.yml \
--force_merge True\
--preprocessor.name base 

### Test detector against gradient-based Linf adversarial attacks on ImageNet100
python main.py \
--config configs/datasets/DIS_ImageNet100.yml \
configs/pipelines/test/DIS_test_ImageNet100.yml \
--force_merge True\
--preprocessor.name ImageNet 


```
## Dependencies
python 3.8.8, PyTorch = 1.10.0, cudatoolkit = 11.7, torchvision, tqdm, scikit-learn, mmcv, numpy, opencv-python, dlib, Pillow
```

### Citation
```
@article{wang2023detecting,
  title={Detecting adversarial faces using only real face self-perturbations},
  author={Wang, Qian and Xian, Yongqin and Ling, Hefei and Zhang, Jinyuan and Lin, Xiaorui and Li, Ping and Chen, Jiazhong and Yu, Ning},
  journal={arXiv preprint arXiv:2304.11359},
  year={2023}
}
```
