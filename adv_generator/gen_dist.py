import json
import torch
import random
import logging
import tempfile
import numpy as np
from copy import copy
from torch.utils.data import Dataset
import torchvision.transforms.functional as F
import math
from PIL import Image, ImageFilter
import os
import cv2
import imageio
import torch.nn as nn

import io
import os, sys
import requests
import PIL

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import torch.nn.functional as F

import json
import torch
import random
import logging
import tempfile
import numpy as np
from copy import copy
import matplotlib.pyplot as plt
from scipy.stats import norm
import os
import cv2
import torch.nn as nn
# ==============================================================
#  函数：cal_dis
#  功能：根据输入的噪声特征集合，计算并返回一个多元高斯分布。
#  对应论文：Eq.(3)
#            μ̂ = 1/N Σ z_k
#            Σ̂ = 1/N Σ (z_k - μ̂)(z_k - μ̂)^T
# ==============================================================
def cal_dis(features, memory = None, dis_type = 'MultivariateNormal', device = 'cpu'):
    '''
    features : [batch, dim]
    '''

    '''
    features : [batch, dim]
        输入的噪声特征，每一行是一个展平后的噪声样本向量。
    memory : tensor, optional
        若提供，则在原有 memory 基础上继续累积新样本。
    dis_type : str
        分布类型，可选 "MultivariateNormal"（多元高斯）或 "Normal"（逐维独立高斯）。
    '''
    # 如果 memory 为空，则直接使用当前特征，否则拼接
    if memory is None:
        memory = features
    else:
        memory = torch.cat((memory, features), 0)

    # 减去均值，得到去中心化样本
    X = memory - memory.mean(0)
    # 计算均值向量（样本均值）
    mean_embed = memory.mean(0).view(1, -1) # empirical class mean
    
    # print('X', X.shape, X)
    # print('mean_embed', mean_embed.shape, mean_embed)

    # 构造单位矩阵（用于正则化协方差）
    eye_matrix = torch.eye(memory.shape[-1], device=device)

    # 计算经验协方差矩阵：Σ = X^T X / N
    temp_precision = torch.mm(X.t(), X) / len(X) # covariance

     # 加上极小正则项，防止奇异矩阵（保证可逆）【原版是0.001】
    # temp_precision += 0.0001 * eye_matrix
    temp_precision += 0.1 * eye_matrix
    # temp_precision += 1e-1 * eye_matrix  # 或 1.0 * eye_matrix

    
    # print('temp_precision', temp_precision.shape, temp_precision)
    # print('eye_matrix', eye_matrix.shape, eye_matrix)
    
    if dis_type == 'MultivariateNormal':
        # 多元高斯分布：N(μ, Σ)
        new_dis = torch.distributions.MultivariateNormal(loc=mean_embed, covariance_matrix=temp_precision) # distribution
    elif dis_type == 'Normal':
        # 普通高斯分布（逐维独立）
        new_dis = torch.distributions.Normal(loc=mean_embed, scale=temp_precision) # distribution
    
    return new_dis, memory

# ==============================================================
#  函数：gen_dist
#  功能：生成指定攻击方法（如 FGSM）在指定数据集上的“对抗噪声分布”。
#        1. 读取攻击生成的噪声图片；
#        2. 将每张噪声 flatten 成向量；
#        3. 计算高斯分布参数 μ、Σ；
#        4. 保存分布参数为 .pt 文件。
#  对应论文：Eq.(2) + Eq.(3)
# ==============================================================
def gen_dist(dataset_name='imagenet100', atk_method='FGSM', eps=4, visualize=True):
    
    print('Generating noise distribution of {} in {}'.format(atk_method, dataset_name))
    # ----------------------------------------------------------
    # 数据路径设定（根据不同数据集选择对应的噪声目录）
    # ----------------------------------------------------------

    # 该路径下存放各类别的噪声图片（每类一个子目录）
    if dataset_name == 'imagenet100':
        adv_data_root = 'E:/Files/code/Dataset/imagenet100_adv_resnet50_train/noises'
        num_per_cls = 10 # 每类取多少张图片计算分布
        
    elif dataset_name =='cifar10':
        adv_data_root = '/home/liangzhenghao/PFD-master/data/cifar10/noises'
        num_per_cls = 100

    # 攻击参数设定（仅用于记录，不影响计算）
    params = {'eps':eps, 'alpha':2, 'steps':10, 'gamma':0}

    scaller = 1 # 噪声缩放系数，可调整噪声幅度

    # 拼接子路径，例如 FGSM/eps4
    sub_root = atk_method + '/eps' + str(params['eps'])
    adv_root = os.path.join(adv_data_root, sub_root)

    # 遍历每个类别文件夹
    class_names = os.listdir(adv_root)
    num_class = len(class_names)

    feas_i = []

    # ----------------------------------------------------------
    # 遍历每个类别，提取噪声特征
    # ----------------------------------------------------------
    for cls in class_names:

        # print('class', cls, ' attack_id', idx)
        cls_root = os.path.join(adv_root, cls)

        img_list = os.listdir(cls_root)

        # 随机选取部分图片用于估计分布
        selected_img_list = img_list[:num_per_cls]

        for img_name in selected_img_list:
            img_path = os.path.join(cls_root, img_name)
            img = cv2.imread(img_path)    # 读取噪声图
            fea = img.reshape(-1)*scaller # flatten 成一个 1D 向量 【CIFAR10 则是 32×32×3 = 3072 维】
            feas_i.append(fea)            # 收集所有噪声样本

    # 转为 numpy 数组 [N, d] （矩阵）
    feas_i = np.array(feas_i)   

    # ----------------------------------------------------------
    # 调用 cal_dis() 计算分布（μ, Σ）
    # ----------------------------------------------------------
    new_dis, _ = cal_dis(torch.Tensor(feas_i), dis_type = 'MultivariateNormal')


    # =====================================================
    # 🟧 可视化部分：单维噪声直方图 + 高斯拟合曲线
    # =====================================================
    if visualize:
        # Flatten 所有噪声像素
        all_noise_values = feas_i.flatten()

        # 拟合高斯分布参数
        mu, std = norm.fit(all_noise_values)

        # 绘制直方图与高斯曲线
        plt.figure(figsize=(7, 5))
        plt.hist(all_noise_values, bins=100, density=True,
                 alpha=0.6, color='gray', label='Noise Histogram')
        xmin, xmax = plt.xlim()
        x = np.linspace(xmin, xmax, 300)
        p = norm.pdf(x, mu, std)
        plt.plot(x, p, color='orange', linewidth=2.5,
                 label=f'Gaussian Fit (μ={mu:.2f}, σ={std:.2f})')

        plt.title(
            f"Noise Distribution Fit - {atk_method.upper()} on {dataset_name.upper()}")
        plt.xlabel("Noise Intensity Value")
        plt.ylabel("Probability Density")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # 保存图片
        save_dir = '/home/liangzhenghao/PFD-master/figs'
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(
            save_dir, f'{dataset_name}_{atk_method}_eps{eps}_noise_distribution.png')
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Visualization saved to: {save_path}")


    # ----------------------------------------------------------
    # 保存分布参数（mean 和 covariance）
    # ----------------------------------------------------------
    dis_dict = {}
    
    # dis_dict['loc'] = new_dis[0].loc
    # dis_dict['covariance_matrix'] = new_dis[0].covariance_matrix
    
    # ⚠️ 这里写成 new_dis[0] 是错误的，new_dis 本身就是分布对象；
    # 正确写法应是 new_dis.loc 和 new_dis.covariance_matrix
    dis_dict['loc'] = new_dis.loc
    dis_dict['covariance_matrix'] = new_dis.covariance_matrix

    sub_root = dataset_name.upper() + '_' + atk_method + '_eps' + str(params['eps']) + '_noise_dist.pt'
    save_root = '/home/liangzhenghao/PFD-master/data/dist'
    save_root = os.path.join(save_root, sub_root)
    torch.save(dis_dict, save_root)

# 生成的.pt文件位于/data/dist/cifar10_FGSM_eps4_noise_dist.pt
# 结构
# {
#   "loc": tensor([3072]),               # 噪声分布均值
#   "covariance_matrix": tensor([3072x3072])  # 噪声分布协方差
# }
# μ=E[η]（均值）,Σ=Cov[η]（协方差）

if __name__=='__main__':
    adv_class_list = ['FGSM']
    for atk_method in adv_class_list:
        gen_dist('cifar10', atk_method, eps = 4, visualize=True)