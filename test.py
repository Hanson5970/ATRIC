import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models import resnet50
from BASNet.model import BASNet
import torch


def grad_image(ori_img, mode = 'plus'):
    # mode: plus, weighted
    # 1、计算图像梯度（Sobel）
    grad_x = cv2.Sobel(ori_img, -1, 1, 0) # grad_x：水平方向梯度（检测垂直边缘）
    grad_y = cv2.Sobel(ori_img, -1, 0, 1) # grad_y：垂直方向梯度（检测水平边缘）

    # 2、取绝对值（去除方向性）
    # 取绝对值后保留梯度幅值；因为我们只关心“变化强度”，不关心方向；输出仍为 uint8 格式的梯度强度图。
    gradx = cv2.convertScaleAbs(grad_x)
    grady = cv2.convertScaleAbs(grad_y)

    # 3、融合两个方向梯度
    # weighted 模式：加权平均；
    # plus 模式（默认）：简单相加，突出强梯度区域；
    # 实际上相加方式更容易凸显梯度能量集中区域（边缘点会更亮）。
    if mode == 'werighted':
        gradxy = cv2.addWeighted(gradx, 0.5, grady, 0.5, 0)
    elif mode == 'plus':
        gradxy = gradx + grady

    # 4、返回融合梯度图，输出形状与原图一致，是一张“亮度越高表示梯度越强”的图像。
    return gradxy

def get_GC_scaler(size):
    # 定义渐变色块的半径，断言保证 size 是偶数（这样能均匀对称）。
    radius = int(size/2) # 渐变色块半径
    assert radius*2 == size

    # 1、生成右下角的 1/4 区域
    # 这段代码生成一个 从中心向边缘逐渐衰减的权重矩阵。
    # 中心点处 r = 0 → partial = 1，
    # 边缘处 r = radius → partial = 0。
    # 形成一个右下象限的亮度梯度。
    GC_scaler_11 = np.zeros((radius, radius)) # 渐变色块scaller右下角 (radius, radius)

    for i in range(GC_scaler_11.shape[0]):
        for j in range(GC_scaler_11.shape[1]):
            r = int(np.sqrt(i**2+j**2)) # 距离中心点半径
            partial = 1 - r / radius
            if partial > 0:
                GC_scaler_11[i,j]= partial # 像素值递减
            else:
                continue
    # 2、生成左下、上半、完整区域
    # 通过对称翻转，把四个象限拼接起来
    # 最终形成一个以中心为亮点、边缘渐暗的对称图案。
    GC_scaler_10 = cv2.flip(GC_scaler_11, 1) # 渐变色块scaller左下角
    GC_scaler_1 = np.concatenate((GC_scaler_10, GC_scaler_11), 1) # 渐变色块scaller下部
    GC_scaler_0 = cv2.flip(GC_scaler_1, 0) # 渐变色块scaller上部
    GC_scaler = np.concatenate((GC_scaler_0, GC_scaler_1), 0) # 渐变色块scaller(size, size)

    # 3、扩展到 RGB 通道
    # 把单通道灰度图扩展为 3 通道（RGB），方便和彩色图像对应。
    GC_scaler = np.expand_dims(GC_scaler, axis=-1)
    GC_scaler = np.repeat(GC_scaler, 3, axis = -1) # (size, size, 3)
    return GC_scaler

def compute_cam(ori_img, cam_model, cam_extractor):
    #compute_cam
    # model = resnet50(pretrained=True).eval()
    img = ori_img.transpose((2,0,1))
    img = torch.tensor(img)
    input_tensor_cam = normalize(resize(img, (224, 224)) / 255., [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # cam_extractor =SmoothGradCAMpp(model,"layer4")
    if torch.cuda.is_available():
        # net.cuda()
        input_tensor_cam = input_tensor_cam.cuda()
    out = cam_model(input_tensor_cam.unsqueeze(0))
    # Retrieve the CAM by passing the class index and the model output
    activation_map = cam_extractor(out.squeeze(0).argmax().item(), out)
    res1 = to_pil_image(activation_map[0].squeeze(0), mode='F')
    #result = overlay_mask(to_pil_image(img), res1 , alpha=0.5)
    cmap = matplotlib.colormaps.get_cmap('jet')
    # Resize mask and apply colormap
    overlay = res1.resize(to_pil_image(img).size, resample=Image.BICUBIC)
    overlay = (255 * cmap(np.asarray(overlay) ** 2)[:, :, :3]).astype(np.uint8)
    #overlay[x][y][0] > 126 即为红色区域
    #print(overlay.shape)
    #print(type(overlay))
    #cam = Image.fromarray(overlay)
    #cam.save(f"./data/{t}_cam.png")
    #plt.imshow(overlay); plt.axis('off'); plt.tight_layout(); plt.show()
    return overlay


def compute_sailency(ori_img, saliency_model):
    #compute sailency map 
    img = ori_img.transpose((2,0,1))
    img = img/np.max(img)
    img = torch.tensor(img)
    img = normalize(resize(img, (256, 256)) , [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
	#print(img)
    img = img.unsqueeze(0)
    inputs_test = img.type(torch.FloatTensor)
    # model_dir = './BASNet/saved_models/basnet.pth'
    # net = BASNet(3,1)
    # net.load_state_dict(torch.load(model_dir))
    if torch.cuda.is_available():
        # net.cuda()
        inputs_test = inputs_test.cuda()
    # net.eval()
    d1,d2,d3,d4,d5,d6,d7,d8 = saliency_model(inputs_test)
    pred = d1[:,0,:,:]
    pred = normPRED(pred)
    predict = pred.squeeze()
    predict_np = predict.cpu().data.numpy()
    im = Image.fromarray(predict_np*255).convert('RGB')
    imo = im.resize((ori_img.shape[1],ori_img.shape[0]),resample=Image.BILINEAR)
    #imo.save(f"./data/{i}_sailency.png")
    pb_np = np.array(imo)
    del d1,d2,d3,d4,d5,d6,d7,d8
    return pb_np	

import os

def visualize_area_mask_save(ori_img, cam_model, saliency_model, cam_extractor, save_dir="mask_vis", img_name="sample"):
    """
    可视化 CAM + 显著性 + 稀疏掩码融合过程，并保存为图片
    """
    os.makedirs(save_dir, exist_ok=True)  # 创建输出目录
    
    # 1️⃣ 原图（转换为 RGB）
    ori_img_rgb = cv2.cvtColor(ori_img, cv2.COLOR_BGR2RGB)
    
    # 2️⃣ 计算 CAM 和 显著性图
    cam = compute_cam(ori_img, cam_model, cam_extractor)
    sailency = compute_sailency(ori_img, saliency_model)

    # 3️⃣ 提取单通道
    cam_0 = cam[...,0]
    sailency_0 = sailency[...,0]

    # 4️⃣ 二值化与融合
    cam_mask = (cam_0 > 125)
    sail_mask = (sailency_0 != 0)
    mask = np.bitwise_or(cam_mask, sail_mask).astype(np.uint8) * 255

    # 5️⃣ 生成 3 通道 mask 并叠加
    mask3d = cv2.merge([mask, mask, mask])
    overlay = cv2.addWeighted(ori_img_rgb, 0.6, mask3d, 0.4, 0)

    # 6️⃣ 保存各阶段结果
    cv2.imwrite(os.path.join(save_dir, f"{img_name}_ori.png"), cv2.cvtColor(ori_img_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(save_dir, f"{img_name}_cam.png"), cam_0)
    cv2.imwrite(os.path.join(save_dir, f"{img_name}_saliency.png"), sailency_0)
    cv2.imwrite(os.path.join(save_dir, f"{img_name}_mask.png"), mask)
    cv2.imwrite(os.path.join(save_dir, f"{img_name}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"[✔] 可视化结果已保存至：{save_dir}")
    print(f"    - {img_name}_ori.png")
    print(f"    - {img_name}_cam.png")
    print(f"    - {img_name}_saliency.png")
    print(f"    - {img_name}_mask.png")
    print(f"    - {img_name}_overlay.png")

    return mask3d, overlay

# 梯度图
# img = cv2.imread('cat.png')
# gradxy = grad_image(img)
# cv2.imwrite('gradient_map.png', gradxy)

# 

# import matplotlib.pyplot as plt
# GC_scaler = get_GC_scaler(256)
# plt.imshow(GC_scaler[:,:,0], cmap='hot')
# plt.title('Gradient Color Scaler Mask')
# plt.colorbar()
# plt.savefig("GC_scaler.png")

cam_model = resnet50(pretrained=True).eval()
cam_model.cuda()
cam_model.eval()

saliency_model = BASNet(3,1)
saliency_model.load_state_dict(torch.load(os.path.join(os.getcwd(), 'BASNet/saved_models/basnet.pth')))
saliency_model.cuda()
saliency_model.eval()

ori_img = cv2.imread("cat.png")
mask3d, overlay = visualize_area_mask_save(
    ori_img,
    cam_model=cam_model,
    saliency_model=saliency_model,
    cam_extractor=cam_extractor,
    save_dir="vis_results",
    img_name="example"
)
