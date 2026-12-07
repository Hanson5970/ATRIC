import os
import cv2
import torch
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use('Agg')   # 防止任何 GUI 弹窗
import matplotlib.pyplot as plt

from torchvision.transforms.functional import normalize, resize, to_pil_image
from BASNet.model import BASNet
from torchcam.methods import SmoothGradCAMpp
from torchvision.models import resnet50

# --------------------
# Sobel 梯度
# --------------------
def grad_image(ori_img):
    grad_x = cv2.Sobel(ori_img, -1, 1, 0)
    grad_y = cv2.Sobel(ori_img, -1, 0, 1)
    gradx = cv2.convertScaleAbs(grad_x)
    grady = cv2.convertScaleAbs(grad_y)
    return gradx + grady


# --------------------
# CAM 可视化
# --------------------
def compute_cam(ori_img, cam_model, cam_extractor):
    img = ori_img.transpose((2,0,1))
    img = torch.tensor(img)

    input_tensor_cam = normalize(
        resize(img, (224, 224)) / 255.,
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )

    if torch.cuda.is_available():
        input_tensor_cam = input_tensor_cam.cuda()

    out = cam_model(input_tensor_cam.unsqueeze(0))
    activation_map = cam_extractor(out.squeeze(0).argmax().item(), out)

    res1 = to_pil_image(activation_map[0].squeeze(0), mode='F')

    cmap = matplotlib.colormaps.get_cmap('jet')
    overlay = res1.resize(
        to_pil_image(img).size,
        resample=Image.BICUBIC
    )
    overlay = (255 * cmap(np.asarray(overlay) ** 2)[:, :, :3]).astype(np.uint8)
    return overlay


# --------------------
# Saliency 可视化
# --------------------
def compute_sailency(ori_img, saliency_model):
    img = ori_img.transpose((2,0,1))
    img = img / np.max(img)
    img = torch.tensor(img)

    img = normalize(resize(img, (256, 256)),
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225])

    img = img.unsqueeze(0).type(torch.FloatTensor)

    if torch.cuda.is_available():
        img = img.cuda()

    d1, _, _, _, _, _, _, _ = saliency_model(img)
    pred = d1[:, 0, :, :]
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)

    predict = pred.squeeze().cpu().data.numpy()
    im = Image.fromarray((predict * 255).astype(np.uint8)).convert('RGB')
    return np.array(im.resize((ori_img.shape[1], ori_img.shape[0])))


# --------------------
# 区域掩码融合
# --------------------
def get_area_mask(ori_img, cam_model, saliency_model, cam_extractor):
    cam = compute_cam(ori_img, cam_model, cam_extractor)
    sailency = compute_sailency(ori_img, saliency_model)

    cam_0 = cam[..., 0]
    cam_1 = cam[..., 1]
    sailency_0 = sailency[..., 0]

    cam_0 = (cam_0 > 125)
    cam_1 = (cam_1 == 255)
    sailency_0 = (sailency_0 != 0)

    res = np.bitwise_or(np.bitwise_or(cam_0, cam_1), sailency_0)

    mask3d = np.expand_dims(res, -1)
    mask3d = np.repeat(mask3d, 3, -1)

    return mask3d.astype(np.uint8) * 255


# --------------------
# 主可视化流程
# --------------------
def visualize_all(image_path, output_dir="./vis_output"):
    os.makedirs(output_dir, exist_ok=True)

    ori_img = cv2.imread(image_path)
    ori_img = cv2.cvtColor(ori_img, cv2.COLOR_BGR2RGB)

    # 1. 加载模型
    cam_model = resnet50(pretrained=True).eval()
    cam_model.cuda()

    saliency_model = BASNet(3,1)
    saliency_model.load_state_dict(torch.load("BASNet/saved_models/basnet.pth"))
    saliency_model.cuda()
    saliency_model.eval()

    cam_extractor = SmoothGradCAMpp(cam_model, "layer4")

    # 2. 计算可视化结果
    gradxy = grad_image(ori_img)
    area_mask = get_area_mask(ori_img, cam_model, saliency_model, cam_extractor)
    grad_masked = (gradxy * (area_mask // 255)).astype(np.uint8)

    # 3. 保存图片
    plt.imsave(f"{output_dir}/01_ori.png", ori_img)
    plt.imsave(f"{output_dir}/02_gradxy.png", gradxy)
    plt.imsave(f"{output_dir}/03_area_mask.png", area_mask)
    plt.imsave(f"{output_dir}/04_grad_masked.png", grad_masked)

    print("Saved visualization results to:", output_dir)


# --------------------
# 主入口
# --------------------
if __name__ == "__main__":
    visualize_all("cat.png")
