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
目录版测试集如有额外子目录（例如 `test/train/`），可给 `evaluate` 添加
`--ignore-extra-class-dirs`。评估只读取官方十类，仍要求十个类别齐全，
并在开始评估前打印实际读取的测试样本数。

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
  并将扰动约束在同一像素预算内。下文的 sparse 组在这条采样路径上加入空间掩膜。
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

### PFD 消融实验

先在服务器项目根目录核查数据。此命令只读，按类别列出图片数以及与标准数量的差值。

```bash
python robust_cifar10.py audit-data --data-root data/cifar10
```

标准训练集每类 5000 张，测试集每类 1000 张。如果只读取了 9177 张测试图像，
请核对原始数据来源。命令会单列测试集额外目录中的图片数，无法据此认定它们属于测试集。
不要直接合并 `test/train/`。恢复完整测试集后用相同测试集重评各组，包括已有的对照权重。
若改变训练集内容或索引顺序，需重新划分、拟合分布并训练各组。

以下各组均在 `pgd-pfd` 下运行，保持在线 PGD 部分不变，逐组与 E1 比较。
E1 是本仓库的 CIFAR-10 分类版 DIS 基线。各行独立改动，E3–E5 均保留 E1 的随机符号和置零。

| 组别 | `--pfd-variant` | 对另外半批训练图像的操作 |
|---|---|---|
| E1 | `original` | 扰动拟合分布的均值和协方差，采样后逐元素随机乘以 −1、0 或 1 |
| E2 | `keep-sign` | 使用相同的置零位置，保留采样值自身的符号，检验独立翻转符号的影响 |
| E3 | `fixed` | 固定拟合均值与协方差，保留数值稳定项，每批仍重新采样 |
| E4 | `gaussian` | 用独立零均值高斯噪声替代拟合分布，匹配 E1 乘符号前的理论平均二阶矩 |
| E5 | `sparse` | 在 E1 上添加空间掩膜，取显著区域与类别响应区域的并集，再与边缘区域求交 |

下面的 Bash 命令使用已有的 FGSM 分布文件。若只想先比较 E1 与 E2，循环中保留
`original keep-sign` 即可。每组使用新目录，避免覆盖既有结果。

```bash
for variant in original keep-sign fixed gaussian; do
  python robust_cifar10.py train --method pgd-pfd --data-root data/cifar10 \
    --distribution results/cifar10_fgsm_distribution.pt \
    --pfd-variant "$variant" --output "results/diag_$variant" || break
done
```

E5 借鉴原论文的空间掩膜思路，适配 32×32 图像，使用 BASNet、冻结的干净 Xception
的 block2 Grad-CAM 和 Sobel。它与原论文的 CAM 实现有差异，在线生成掩膜也会增加训练耗时。
请使用同一训练划分下的干净分类器和预训练 BASNet 完整参数字典，按实际路径填写。

```bash
python robust_cifar10.py train --method pgd-pfd --data-root data/cifar10 \
  --distribution results/cifar10_fgsm_distribution.pt --pfd-variant sparse \
  --cam-checkpoint results/cifar10_clean/last.pt \
  --basnet-weights BASNet/saved_models/basnet_bsi/basnet.pth --output results/diag_sparse
```

每轮的 `metrics.csv` 额外记录组名及 PFD 分支的样本数 `pfd_count`、平均最大绝对扰动
`pfd_linf_255`、逐图均方根扰动的平均值 `pfd_rms_255`、非零通道元素比例
`pfd_nonzero_fraction`。两项强度均以 1/255 为单位，使用预算截断和图像裁剪后的实际差值。
相同预算下各组的实际强度仍可能不同，尤其要核查 E3、E4、E5。单独使用 `--method pfd`
做消融时，各组均应显式填写 `--pfd-variant`，使选图和采样的随机数流相互独立。

E5 还记录显著图覆盖率 `saliency_fraction`、Grad-CAM 在显著区域以外新增且通过边缘筛选
的像素占比 `cam_added_fraction` 和最终掩膜覆盖率 `spatial_mask_fraction`。三项都以
PFD 分支全部空间像素为分母。若第一项接近 1 且第二项接近 0，说明当前阈值下 Grad-CAM
对最终掩膜的影响很小。

先按验证集 PGD 准确率选模。与 `pgd-clean` 比较可以判断增加 PFD 的收益，与全批
`pgd` 比较可以判断方案相对标准训练的表现。确定方案后再统一测试，例如

```bash
python robust_cifar10.py evaluate --data-root data/cifar10 \
  --checkpoint results/diag_keep-sign/best.pt --autoattack
```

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
