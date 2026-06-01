import torch
import math
import cv2
import numpy as np
from shapely.geometry import Polygon
def fitness(positions, ship_center, diag):
    """
    confidence : 检测器平均置信度   (标量)
    positions  : N_patch × 3 tensor (每个补丁中心)
    ship_center: 3‑D tensor
    alpha      : 惩罚权重
    --------------------------------------------
    返回: 更综合的损失 (值越小越好)
    """
    # ① 计算每个 patch 到船中心的欧氏距离
    dist = torch.norm(positions - ship_center, dim=1)   # shape (N_patch,)

    # ② 可以用平均，也可以用 sum
    penalty = torch.mean(dist)      # 远离→penalty大

    return penalty / diag

# Gaussian repulsion
def repulsion_gaussian(positions, sigma=100):
    N = positions.shape[0]
    rep = 0.
    for i in range(N):
        for j in range(i+1, N):
            dij2 = torch.sum((positions[i]-positions[j])**2)
            rep += torch.exp(-dij2 / (2*sigma*sigma))
    return rep

# Inverse repulsion
def repulsion_inverse(positions, eps=0.02):
    N = positions.shape[0]
    rep = 0.
    for i in range(N):
        for j in range(i+1, N):
            dij = torch.norm(positions[i]-positions[j])
            rep += 1.0 / (dij + eps)
    return rep

def get_rotated_box_points(cx, cy, w, h, angle):
    """
    根据旋转框参数计算4个顶点坐标
    angle：逆时针旋转角度，单位：度
    返回4个点坐标，顺时针顺序
    """
    angle = math.radians(angle)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    # 框的半宽高
    dw = w / 2
    dh = h / 2

    # 未旋转框的4个点，相对于中心
    pts = np.array([
        [-dw, -dh],
        [dw, -dh],
        [dw, dh],
        [-dw, dh]
    ])

    # 旋转并平移
    rotated_pts = []
    for x, y in pts:
        rx = x * cos_a - y * sin_a + cx
        ry = x * sin_a + y * cos_a + cy
        rotated_pts.append((rx, ry))
    return rotated_pts

def rotated_iou(box1, box2):
    # 把tensor转为float类型
    box1 = [x.item() if isinstance(x, torch.Tensor) else x for x in box1]
    box2 = [x.item() if isinstance(x, torch.Tensor) else x for x in box2]

    poly1 = Polygon(get_rotated_box_points(*box1))
    poly2 = Polygon(get_rotated_box_points(*box2))

    if not poly1.is_valid or not poly2.is_valid:
        return 0.0

    inter_area = poly1.intersection(poly2).area
    union_area = poly1.area + poly2.area - inter_area

    if union_area == 0:
        return 0.0
    else:
        return inter_area / union_area
def unify_box_format(box):
    cx, cy, w, h, angle = box
    if w < h:
        w, h = h, w
        angle = (angle + 90) % 180
    angle = angle % 180
    return [cx, cy, w, h, angle]

    
def points_to_rotated_box(points):
    """
    将四点坐标转为 (cx, cy, w, h, angle)，角度为 OpenCV 格式（[-90, 0））
    """
    rect = cv2.minAreaRect(np.array(points, dtype=np.float32))
    # rect = ((cx, cy), (w, h), angle)
    (cx, cy), (w, h), angle = rect

    # 保证长边为 w，短边为 h
    if w < h:
        w, h = h, w
        angle += 90.0

    return [cx, cy, w, h, angle]

def angle_diff(pred_angle, gt_angle):
    """计算角度差（考虑周期性）"""
    diff = abs(pred_angle - gt_angle) % 180
    return min(diff, 180 - diff)


def predict_conf_angle(images, labels, model):
    model.to('cpu')  # 保证模型在 CPU
    total = 0
    success = 0
    all_confs = []
    all_iou_losses = []
    all_angles_losses = []
    for idx, img in enumerate(images):
        total += 1
        img = img.unsqueeze(0).cpu()
        results = model(img)
        obb = results[0].obb  # OBB prediction results
        label = labels[idx]  # 获取对应的标签
        points = label[:7] 
        gt_box = points_to_rotated_box(points)  # 转换为旋转框格式
        gt_box = unify_box_format(gt_box)  # 确保格式统一
        if obb is not None and hasattr(obb, 'data'):
            preds = obb.data  # shape: (num_boxes, 7): x, y, w, h, angle, conf, cls
            
            if preds.numel() > 0:
                # 置信度是第5列，角度是第4列（从0开始）
                confs = preds[:, 5]
                angles = preds[:, 4] * 180.0 / np.pi  # 转换为度数
                x = preds[:, 0]
                y = preds[:, 1]   
                w = preds[:, 2] 
                h = preds[:, 3] 
                index  = confs.argmax()
                all_confs.append(confs.max().cpu())  # 最大置信度
                pre_box = [x[index].item(), y[index].item(), w[index].item(), h[index].item(), angles[index].item()]
                pre_box = unify_box_format(pre_box)
                iou_loss = rotated_iou(pre_box, gt_box)  # 计算 IoU
                angle_loss = angle_diff(pre_box[4], gt_box[4])
                all_iou_losses.append(torch.tensor(iou_loss).cpu())
                all_angles_losses.append(torch.tensor(angle_loss).cpu())
                if iou_loss < 0.5 or confs.max() < 0.5:
                    success += 1
            else:
                all_confs.append(torch.tensor(0.0).cpu())
                all_angles_losses.append(torch.tensor(0.0).cpu())
                all_iou_losses.append(torch.tensor(0.0).cpu())
                success += 1
        else:
            all_confs.append(torch.tensor(0.0).cpu())
            all_angles_losses.append(torch.tensor(0.0).cpu())
            all_iou_losses.append(torch.tensor(0.0).cpu())
            success += 1

    avg_conf = torch.mean(torch.stack(all_confs))
    avg_angle = torch.mean(torch.stack(all_angles_losses))
    avg_iou = torch.mean(torch.stack(all_iou_losses))
    asr = success / total if total > 0 else 0.0 
    print(f"平均置信度: {avg_conf}, 平均角度损失: {avg_angle}, 平均 IoU: {avg_iou}, ASR: {asr:.4f}")
    return avg_conf, avg_angle, avg_iou, asr