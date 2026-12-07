import torch
import numpy as np
import os
import time
import random
from torchvision import transforms
import argparse
import cv2
from torch.utils.data import Dataset
from PIL import Image
import latexify
import math
# 生成噪声代码

def run_normal_cls_save_pic(atk_method, dataset_name, num_per_cls, params, split, save_img):
    # save: torch.pt, normalized adversarial input tensor
    """
    功能：
        从干净样本和对抗样本中提取噪声（adv - clean），
        并将噪声图像保存到本地，用于后续生成噪声分布。
    对应论文部分：
        Section 4.1 Eq.(2): η_k = Attack(x_k) − x_k
    """
    print('\n Attack dataset ', dataset_name)

    if dataset_name == 'CIFAR10':
        LABEL = CIFAR10_LABEL  
        # adv_data_root = 'E:/Files/code/Dataset/cifar10_adv_wrn28_' + split  # 对抗样本根目录

        adv_data_root = '/home/liangzhenghao/PFD-master/data/cifar10'                              # 对抗样本根目录
        clean_data_root = '/home/liangzhenghao/PFD-master/data/cifar10/train'                            # 干净样本根目录
        transform = transforms.Compose([])                            # CIFAR10无需缩放

    elif dataset_name == 'ImageNet100':
        LABEL = IMAGENET100_LABEL
        adv_data_root = 'E:/Files/code/Dataset/imagenet100_adv_resnet50_' + split
        clean_data_root = 'E:/Files/code/Dataset/imagenet100/' + split
        transform = transforms.Compose([
        transforms.Resize(256), 
        transforms.CenterCrop(224)
        ]) # ImageNet 图像标准化裁剪
    
    print(' Attack algorithm ', str(atk_method))
    
    # 遍历所有类别文件夹
    class_names = os.listdir(clean_data_root)
    num_class = len(class_names)

    for cls in class_names:
        
        clean_root = os.path.join(clean_data_root, cls) # 当前类别干净样本路径
        print("clean_root" + clean_root)
        # 对抗样本路径：pt_advs/<攻击名>/eps<值>/<类别>
        sub_root = 'pt_advs/' + atk_method + '/eps' + str(params['eps'])
        adv_root = os.path.join(adv_data_root, sub_root, cls)  #/home/liangzhenghao/PFD-master/data/cifar10/pt_advs/FGSM/eps4
        print("adv_root" + adv_root)
        # 噪声保存路径：noises/<攻击名>/eps<值>/<类别>
        noise_sub_root = 'noises/' + atk_method + '/eps' + str(params['eps'])
        save_root = os.path.join(adv_data_root, noise_sub_root, cls) #/home/liangzhenghao/PFD-master/data/cifar10/noises/FGSM/eps4
        print("save_root:" + save_root)

        # 若不存在则创建路径
        if not os.path.exists(save_root):
            os.makedirs(save_root) # 创建数据保存路径
        # else:
        #     # 若已存在噪声文件夹则直接返回（避免重复计算）
        #     return
        
        # 选择每个类别下的若干图像
        # img_list = os.listdir(clean_root)
        img_list = sorted(os.listdir(clean_root))
        selected_img_list = img_list[:num_per_cls]

        # 遍历每张图像，计算噪声
        for img_name in selected_img_list:
            ori_img_dir = os.path.join(clean_root, img_name)
            
            if not img_name.endswith('.png'):
                img_name = img_name.split('.')[0] + '.png'  # 统一文件名后缀
            adv_img_dir = os.path.join(adv_root, img_name)

            # === 加载干净样本 ===
            ori_img = Image.open(ori_img_dir)
            ori_img = ori_img.convert("RGB")
            if dataset_name == 'ImageNet100':
                ori_img = transform(ori_img) 

            # === 加载对抗样本 ===
            adv_img = Image.open(adv_img_dir)
            adv_img = adv_img.convert("RGB")

            # === 转为 numpy 数组，便于像素级运算 ===
            ori_img = np.array(ori_img)
            adv_img = np.array(adv_img)

            # === 计算像素级噪声 ===【核心代码】
            # 对应论文 Eq.(2): η_k = Attack(x_k) − x_k
            noise = adv_img.astype(np.int32) - ori_img.astype(np.int32)

            # 取绝对值，只保留扰动强度，不区分正负方向
            # 如果希望保留扰动方向，可去掉 np.absolute()
            noise = np.absolute(noise)
            
            # 保存噪声图像
            if save_img:
                # save image
                # 注意此处 [:,:, [2,1,0]] 是把 BGR 转为 RGB 格式
                _ = save_adv_image(noise[:,:,[2,1,0]], img_name, save_root)
                
    print('noise generation compete')

"""占位函数：后续可能用于基于已有噪声生成近似分布"""
  
def gen_noise(atk):
    return

# ====== 类别标签映射表（CIFAR10 & ImageNet100） ======
IMAGENET100_LABEL = {'Americanegret': 0, 'Bread': 1, 'Grasshopper': 2, 'ModelT': 3, 'Oriole': 4, 'Persiancat': 5, 'Recordsheet': 6, 'Rottweiler': 7, 'SaintBernard': 8, 'Siamese': 9, 
                     'Tram': 10, 'artichoke': 11, 'badger': 12, 'beerbottle': 13, 'birdhouse': 14, 'bottlecap': 15, 'butterfly': 16, 'butternutsquash': 17, 'carrier': 18, 'carton': 19, 
                     'carwheel': 20, 'cassetteplayer': 21, 'catamaran': 22, 'chickadee': 23, 'chiffonier': 24, 'chimpanzee': 25, 'coffeepot': 26, 'convertible': 27, 'crocodile': 28, 'cucumber': 29, 
                     'daybed': 30, 'desktopcomputer': 31, 'digitalclock': 32, 'dishrag': 33, 'dustcart': 34, 'firetruck': 35, 'fly': 36, 'freightcar': 37, 'gartersnake': 38, 'gibbon': 39, 
                     'goldfish': 40, 'golfball': 41, 'gorilla': 42, 'greatgreyowl': 43, 'horn': 44, 'hourglass': 45, 'husky': 46, 'hyaena': 47, 'jeep': 48, 'keypad': 49, 
                     'leatherbackturtle': 50, 'leopard': 51, 'limpkin': 52, 'lizard': 53, 'malamute': 54, 'mask': 55, 'matchstick': 56, 'measuringcup': 57, 'minibus': 58, 'missile': 59, 
                     'mobilehome': 60, 'monitor': 61, 'moped': 62, 'numbfish': 63, 'ostrich': 64, 'person': 65, 'piano': 66, 'pooltable': 67, 'projector': 68, 'radiotelescope': 69, 
                     'recreationalvehicle': 70, 'reflexcamera': 71, 'revolver': 72, 'rocker': 73, 'rule': 74, 'runningshoe': 75, 'schoolbus': 76, 'soapdispenser': 77, 'stonewall': 78, 'stoplight': 79, 
                     'streetsign': 80, 'submarine': 81, 'suspensionbridge': 82, 'tabby': 83, 'tablelamp': 84, 'tank': 85, 'taxi': 86, 'thatch': 87, 'tileroof': 88, 'trifle': 89, 
                     'trimaran': 90, 'vase': 91, 'warplane': 92, 'washer': 93, 'watertower': 94, 'web': 95, 'whitefox': 96, 'wolfspider': 97, 'wool': 98, 'yurt': 99}

CIFAR10_LABEL = {"airplane":0, "automobile":1, "bird":2, "cat":3, "deer":4, 
                 "dog":5, "frog":6, "horse":7, "ship":8, "truck":9}

def save_adv_image(image, img_name, output_dir):#保存图片
    """Saves images to the output directory.
    input numpy.array (H,W,C) image, img_name
    """
    """
    保存噪声图像到指定目录
    输入：numpy.ndarray(H, W, C)，像素范围应为 [0,255]
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    # path = src + '.jpg'
    image = np.clip(image, 0, 255).astype(np.uint8)
    if img_name.endswith('.png'):
        cv2.imwrite(os.path.join(output_dir, img_name), image.astype(np.uint8))
        # print('saving ', img_name)
    elif img_name.endswith('.jpg'):
        img_name = img_name.split('.jpg')[0]
        cv2.imwrite(os.path.join(output_dir, img_name+'.png'), image.astype(np.uint8))
    elif img_name.endswith('.JPEG'):
        img_name = img_name.split('.JPEG')[0]
        cv2.imwrite(os.path.join(output_dir, img_name+'.png'), image.astype(np.uint8))
        # print('saving ', img_name+'.png')
    return os.path.join(output_dir, img_name)

class ImageList_Dataset(Dataset):
    """
    标准 PyTorch Dataset 类，用于从图像文件夹中加载图像及标签
    """
    def __init__(self, data_root, transform, label, max_num=None):

        self.transform = transform

        if max_num is not None:
            self.image_list = os.listdir(data_root)[:max_num]
        else:
            self.image_list = os.listdir(data_root)

        self.label = label
        self.data_root = data_root
        # random.shuffle(self.image_list)

    def __getitem__(self, item):
        # [img_path, gt_str] = self.image_list[item].split('\t')
        img_name = self.image_list[item]
        img_path = os.path.join(self.data_root, img_name)
        img = Image.open(img_path)
        img = img.convert("RGB")
        label = self.label
        img = self.transform(img)
        return img, label, img_name
    
    def __len__(self):
        return len(self.image_list)
    
def str2bool(v):
    """
    将字符串参数转为布尔值
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def input_args():
    """
    命令行参数定义
    """
    parser = argparse.ArgumentParser()

    parser.add_argument("--cuda_id", type=int, default=0,
                        help="The GPU ID")
    parser.add_argument("--save_dir", type=str, default='./data',
                        help="data list save path")
    parser.add_argument("--batch_size", type=int, default=100,
                        help="training & validation batch size")
    parser.add_argument("--save_img", type=str2bool, default=True,
                        help="save images or not")
    parser.add_argument("--dataset", type=str, default='CIFAR10',
                        help="base dataset name")
    parser.add_argument("--split", type=str, default='train',
                        help="train or test")
    parser.add_argument("--targeted", type=str, default=False,
                        help="calculate attack success rate or not")
    # parser.add_argument("--attack_list", type=str, default=['FGSM', 'PGD', 'VNIFGSM','DIFGSM','MIFGSM', 'NIFGSM', 'SINIFGSM','BIM','RFGSM'], help="face model ")
    parser.add_argument("--attack_list", type=str, default=['FGSM'],
                        help="face model ")
    parser.add_argument("--attack", type=str, default=None,
                        help="face model ")
    parser.add_argument("--gpu", type=str, default='0',
                        help="set gpu ")
    parser.add_argument("--num_per_cls", type=int, default=-1,
                        help="number [er class] ")
    parser.add_argument("--eps", type=int, default=4,
                        help="eps ")
    # clf model
    parser.add_argument("--clf_dir", type=str, default='E:/Files/code/Adv_Defense/Adv_Training/ensemble/net_weights/Clean/wrn-28-10-dropout0.3.pth')

    return parser.parse_args()

def main():
    """
    主入口函数：遍历攻击方法，提取噪声
    """
    args = input_args()
    dataset_name = args.dataset
    if args.num_per_cls == -1:
        num_per_cls = 100 if dataset_name == 'CIFAR10' else 10
    else:
        num_per_cls = args.num_per_cls
    
    eps = 8 if args.eps is None else args.eps#[5,10,15] 
    params = {'eps':eps, 'alpha':2, 'steps':10, 'gamma':0}

    # 若指定单一攻击方法则只生成该攻击的噪声
    if args.attack is not None:
        atk_method = args.attack
        run_normal_cls_save_pic(atk_method, dataset_name, num_per_cls, params, args.split, args.save_img)
    else:
        # 否则批量处理攻击列表
        for atk_method in args.attack_list:
            run_normal_cls_save_pic(atk_method, dataset_name, num_per_cls, params, args.split, args.save_img)
    
if __name__=='__main__':
    main()