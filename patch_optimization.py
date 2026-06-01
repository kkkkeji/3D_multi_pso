import numpy as np
import os
import cv2
from tqdm import tqdm
# from simulate import *
import simulate as sim
import shutil
from ultralytics import YOLO
import matplotlib.pyplot as plt
import random
import copy
from LossFunction import *
import uuid
# pyredner.set_use_gpu(False)
# Use GPU if available
# pyredner.set_use_gpu(torch.cuda.is_available())
device = torch.device("cpu")

# def l2_distance_batch(adv_imgs, ref_imgs):
#     """
#     adv_imgs / ref_imgs: torch.Tensor, shape (B,C,H,W), 值∈[0,1]
#     返回: 标量 L2 距离 (均方误差)
#     """
#     return (adv_imgs - ref_imgs).pow(2).mean()   # 已对 B,C,H,W 全维取均值

def l2_distance_batch(adv_imgs, ref_imgs, eps=1e-8):
    """
    仅对有变化的像素点求 L2 距离（即排除无差异区域）。
    参数：
        - adv_imgs: 对抗图像，(B, C, H, W)
        - ref_imgs: 原图像，(B, C, H, W)
        - eps: 防止除零
    返回：
        - 标量 L2（仅计算有差异的像素点）
    """
    diff = adv_imgs - ref_imgs                  # (B,C,H,W)
    diff_squared = diff.pow(2)

    # 计算每个像素是否有变化：对三个通道任意有差异就算作“变了”
    pixel_diff_mask = (diff.abs() > 1e-5).any(dim=1)  # (B,H,W) -> 每个像素是否有变化

    # 统计变了多少个像素（总共是 B×H×W 个）
    num_changed_pixels = pixel_diff_mask.sum().float()

    # 只统计差异像素的误差：mask -> broadcast 到 (B,C,H,W)
    mask_expanded = pixel_diff_mask.unsqueeze(1).expand_as(diff_squared)
    diff_selected = diff_squared[mask_expanded]  # 只取有变化的地方

    return diff_selected.mean() if num_changed_pixels > 0 else torch.tensor(0.0, device=adv_imgs.device)


# 生成位置更新的时间表
def sh_selection(n_queries, it):
    """ schedule to decrease the parameter p """

    t = max((float(n_queries - it) / n_queries - .0) ** 1., 0) * .75

    return t

# 初始化补丁坐标
def init_population(population, xmin, xmax, ymin, ymax, zmin, zmax):
    seeds, dim = population.shape
    N_patch = dim // 5            # 每 patch 5 个连续参数

    for s in range(seeds):
        for k in range(N_patch):
            base = k * 5
            # 位置坐标
            population[s, base]   = random.uniform(xmin, xmax)
            population[s, base+1] = random.uniform(ymin, ymax)
            population[s, base+2] = random.uniform(zmin, zmax)
            # 发射率 e ∈ [0.2 , 0.8]
            population[s, base+3] = random.uniform(0.1, 0.9)
            # 温度 e ∈ [280 , 450]
            population[s, base+4] = random.uniform(280, 450)
    return population

def clip(population, xmin, xmax, ymin, ymax, zmin, zmax):
    seeds, dim = population.shape
    N_patch = dim // 5  
    for row in population:
        for k in range(N_patch):
            base = k * 5
            # 位置
            row[base]   = np.clip(row[base],   xmin, xmax)
            row[base+1] = np.clip(row[base+1], ymin, ymax)
            row[base+2] = np.clip(row[base+2], zmin, zmax)
            # 发射率
            row[base+3] = np.clip(row[base+3], 0.1, 0.9)    
            # 温度
            row[base+4] = np.clip(row[base+4], 280, 450)        
    return population

def save_images(output_folder, category, images):
    """
    存储多张 numpy 格式的图像，自动编号。

    Args:
        output_folder (str): 总的存储文件夹
        category (str): 子类别（例如 'clean', 'adv'）
        images (list or np.ndarray): 图像列表，每个元素形状为 (H, W, 3)
        prefix (str): 图像文件名前缀
    """
    save_path = os.path.join(output_folder, 'images', category)
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    res = 0
    # 逐张存储
    for _, img in enumerate(images): 
        filename = f"{res * 10 + 100001}.png"  # 例如 img_000.png, img_001.png
        img_np = img.permute(1, 2, 0).detach().cpu().numpy() 
        img_uint8 = (img_np * 255).astype(np.uint8)  # 转换回 0-255
        cv2.imwrite(os.path.join(save_path, filename), img_uint8)
        res = res + 1
    
    print(f"✅ {len(images)} 张图像已存储到 {save_path}")


class Attack:
    def __init__(self, params):
        self.params = params
        self.process = []



    def load_label_folder(self, txt_folder):
        """
        加载一个文件夹中所有txt标签文件（每个文件对应一张图像），格式为：
        cls x1 y1 x2 y2 x3 y3 x4 y4
        """
        label_list = []
        filenames = sorted(os.listdir(txt_folder))  # 排序保证顺序一致
        for fname in filenames:
            if fname.endswith('.txt'):
                fpath = os.path.join(txt_folder, fname)
                with open(fpath, 'r') as f:
                    line = f.readline().strip()
                    if line:  # 防止空行
                        nums = list(map(float, line.split()))
                        cls = int(nums[0])
                        coords = np.array(nums[1:]).reshape(4, 2) * 512.0  # 4个点
                        label_list.append(coords)
        return label_list
    
    def predict_asr(self, images, model):
        all_confs = []
        total = 0
        success = 0
        for img in images:
            total+=1
            img = img.unsqueeze(0)
            results = model.model(img)
            pred = results[0]
            confs = pred[:, 4, :]
            if confs.numel() > 0:  # 确保不为空
                all_confs.append(confs.max())# 转换为 Python float     
                if confs.max()<=0.5:
                    success+=1
            else:
                success+=1
        asr = success/total
        return asr
    
    def predict_bce(self, images, model):
        """
        返回多视角下平均 BCE 攻击 loss
        """
        all_bce = []
        for img in images:
            img = img.unsqueeze(0)
            results = model.model(img)
            pred = results[0]

            if pred.numel() == 0:
                all_bce.append(torch.tensor(0.0, dtype=torch.float32))
                continue

            confs = pred[:, 4]  # 假设单类别检测，shape: (N,)
            target = torch.zeros_like(confs)  # 希望置信度越接近0越好

            bce = torch.nn.functional.binary_cross_entropy(confs, target)
            all_bce.append(bce)

        avg_bce = torch.mean(torch.stack(all_bce))
        return avg_bce


    # 存储优化结果
    '''当攻击过程完成时，将对抗性样本、位置、补丁等信息保存到指定目录'''
    def completion_procedure(self, G_best, conf_G, loss_G, angle_G, iou_G, asr_G,best_images):
        """
        保存对抗攻击完成后的结果。

        Args:
            adversarial: 是否攻击成功的标志。
            x_adv: 对抗样本。
            queries: 查询次数。
            loc: 对抗补丁的位置。
            loss_function: 用于评估目标检测的函数实例。
            patch_geno: 对抗补丁的基因组信息。
        """
        # 确保存储路径存在
        save_dir = self.params["save_directory"]
        os.makedirs(save_dir, exist_ok=True)
        final_map = conf_G
        data = {
            "adversary": best_images,               # 对抗样本
            "conf": conf_G,   
            "angle": angle_G,                    # 角度损失
            "iou": iou_G,                        # IoU 损失
            "asr": asr_G,                        # 攻击成功率
            "loss": loss_G,                    # 对抗样本的 mAP
            "G_best":G_best,
            "process": self.process           # 过程记录
        }
        np.save(os.path.join(save_dir, "attack_result.npy"), data, allow_pickle=True)
        # np.save(self.params["save_directory"], data, allow_pickle=True)

        # 保存对抗样本为图片（转换范围为 0-255）
        res = 0
        # 逐张存储
        for _, img in enumerate(best_images): 
            filename = f"{res * 10 + 100001}.png"  # 例如 img_000.png, img_001.png
            img_np = img.permute(1, 2, 0).detach().cpu().numpy() 
            img_uint8 = (img_np * 255).astype(np.uint8)  # 转换回 0-255
            cv2.imwrite(os.path.join(save_dir, filename), img_uint8)
            res = res + 1
        
        # 记录攻击信息到 txt 文件
        info_path = os.path.join(save_dir, "attack_info.txt")
        with open(info_path, "w") as f:
            f.write("Attack Completion Information\n")
            f.write("=" * 40 + "\n")
            f.write(f"Adversarial Attack Success:\n")
            f.write(f"Queries Used:\n")
            f.write(f"Average Confidence: {conf_G:.4f}\n")
            f.write(f"Angle Loss: {angle_G:.4f}\n")
            f.write(f"IoU Loss: {iou_G:.4f}\n")
            f.write(f"Final ASR: {asr_G:.4f}\n")
            f.write(f"Final loss: {loss_G:.4f}\n")
            f.write(f"Patch Genome: {G_best}\n")
            f.write("=" * 40 + "\n")
            f.write("Process Log:\n")
            for step in self.process:
                geno, conf_step, loss_step = step   # 按顺序解包
                f.write(f"conf = {conf_step:.4f}, loss = {loss_step:.4f}\n")
                f.write(f"G_best = {geno}\n\n")

        print(f"Attack results saved in {save_dir}")

    def optimise(self):
        # initialize
        model = YOLO(self.params["model_path"])
        model.eval()

        label_path = "label/yolo"
        labels = self.load_label_folder(label_path)  # 加载标签文件夹

        obj_ship = sim.pyredner.load_obj("IR_ship5-ocean.obj", return_objects=True, device=device)  # 加载对象
        materials_ship = sim.parse_mtl_file('IR_ship5-ocean.mtl')
        # 按顺序为材质对象添加 name 属性
        material_names = list(materials_ship.keys())
        for obj, material_name in zip(obj_ship, material_names):
            if obj.material is not None:
                obj.material.name = material_name
        # 计算第一个物体的中心
        target_ship = obj_ship[0]
        vertices = target_ship.vertices
        ship_center = torch.mean(vertices, dim=0)

        # ---------- 在 queries 循环之前做一次 ----------
        clean_scene  = [copy.deepcopy(o) for o in obj_ship]
        clean_images = sim.simulate_infrared_scene(clean_scene, ship_center)   # list[Tensor]
        clean_images = clean_images.detach()        # 不参与梯度，只用来对比


        ship_only = [copy.deepcopy(o) for o in obj_ship
             if o.material is None or o.material.name != "Ocean"]
        ship_xmin, ship_xmax, _, _, ship_zmin,ship_zmax = sim.get_ship_bounds(ship_only)
        ship_w = min(ship_xmax - ship_xmin, ship_zmax - ship_zmin)       # 横向宽度(取较小轴)

        custom_obj = sim.pyredner.load_obj("JFSQ.obj", return_objects=True, device=device)
        materials_custom = sim.parse_mtl_file('JFSQ.mtl')
        # 按顺序为材质对象添加 name 属性
        patch_names = list(materials_custom.keys())
        for obj, material_name in zip(custom_obj, patch_names):
            if obj.material is not None:
                obj.material.name = material_name

        # 假设有 N 个物体
        N = self.params["N"]
        dim_patch = 5
        omega, c1, r1, c2, r2 = 0.9, 1.6, 0.5, 1.4, 0.5
        queries = self.params["queries"]
        seeds = self.params["seeds"]
        ratio = self.params["ratio"]
        alpha = self.params["alpha"]
        beta = self.params["beta"]
        gamma = self.params["gamma"]
        population = np.zeros((seeds, N * dim_patch))
        unit = np.zeros((1, 5))

        xmin, xmax, ymin, ymax, zmin,zmax = sim.get_ship_bounds(obj_ship)
        box_w = min(xmax - xmin, zmax - zmin)
        population = init_population(population, xmin, xmax, ymin, ymax, zmin, zmax)
        conf = np.zeros((1, seeds))
        angle = np.zeros((1, seeds))
        iou = np.zeros((1, seeds))
        bce = np.zeros((1, seeds))
        asr = np.zeros((1, seeds))
        loss = np.zeros((1, seeds))
        P_best = np.zeros_like(population)
        conf_p = np.ones((1, seeds))
        angle_p = np.ones((1, seeds))
        iou_p = np.ones((1, seeds)) * 5
        bce_p = np.ones((1, seeds))
        asr_p = np.ones((1, seeds)) 
        loss_p = np.ones((1, seeds)) * 5
        G_best = np.zeros((1, N * dim_patch))
        conf_G = 1
        angle_G = 1
        iou_G = 1
        bce_G = 1
        asr_G = 1
        loss_G = 5
        V = np.zeros_like(population)
        a, b = population.shape
        patch = sim.prepare_scaled_patch(custom_obj[0], ship_w, ratio)
        orig_material  = patch.material        # 原始材质
        orig_vertices = patch.vertices.clone()
        center= torch.mean(orig_vertices, dim=0, keepdim=True)

        mean_center = 0.4004325866699219
        std_center = 0.13433142006397247
        mean_repul = 4.661773709813133e-05
        std_repul = 0.00021865642338525504
        mean_l2 = 0.002323796972632408
        std_l2 = 0.00028000041493214667
            
        def make_one_patch(px, py, pz, emiss, temp, unique_name):
            p = copy.deepcopy(patch)

            # ① 为材质创建独立实例
            p.material = copy.deepcopy(orig_material)

            # ② 生成唯一名字  Patch_<循环id>_<patchidx>_<随机6位>
            # unique_name = f"Patch_{iter_id}_{idx}_{uuid.uuid4().hex[:6]}"
            p.material.name = unique_name

            # ③ 把温度写进全局字典
            sim.temperatures[unique_name] = float(temp)

            # ④ 其他属性：位置 / 发射率
            translation = torch.tensor([px, py, pz]).unsqueeze(0)
            p.vertices  = (orig_vertices - center + translation).float()
            p.light_intensity[:] = torch.tensor([emiss]*3)

            return p
        
        last_names = []
        tag_break = 0
        for query in tqdm(range(queries)):

            if tag_break == 1:
                break
            for seed in range(seeds):
                patchs = []
                positions = []  
                names_this  = []
                for k in range(N):
                    base = k * dim_patch
                    px, py, pz, e, temperature = population[seed, base: base+5]
                    # 记录坐标中心
                    positions.append([px, py, pz])
                    # 生成补丁
                    # patch_i = copy.deepcopy(patch)  
                    unique_name = f"Patch_{query}_{seed}_{k}"
                    names_this.append(unique_name)
                    patch_i = make_one_patch(px, py, pz, e, temperature, unique_name)
                    # translation = torch.tensor([px, py, pz]).unsqueeze(0)
                    # patch_i.vertices = (orig_vertices - center + translation).float()
                    # patch_i.light_intensity[:] = torch.tensor([e, e, e])
                    patchs.append(patch_i)
                positions = torch.tensor(positions, dtype=torch.float32)   # shape (N_patch,3)

                # ---------- 渲染一次 ----------
                ship_clones = [copy.deepcopy(o) for o in obj_ship]  # pyredner 的深拷贝
                scene_objects = ship_clones + patchs
                images = sim.simulate_infrared_scene(scene_objects, ship_center)
                adv_images = images.detach()

                # ---------- 用完立即删除 ----------
                for n in names_this:
                    sim.temperatures.pop(n, None)
                conf[0][seed], angle[0][seed], iou[0][seed], asr[0][seed] = predict_conf_angle(images, labels, model)
                # bce[0][seed] = self.predict_bce(images, model)
                # asr[0][seed] = self.predict_asr(images, model)
                center_penalty = fitness(positions, ship_center, 4*ship_w)
                repul = repulsion_gaussian(positions, sigma=0.1*ship_w)
                l2_penalty = l2_distance_batch(adv_images, clean_images)
                norm_center = (center_penalty - mean_center) / std_center
                norm_repul = (repul - mean_repul) / std_repul
                norm_l2 = (l2_penalty - mean_l2) / std_l2

                loss[0][seed] = conf[0][seed] + iou[0][seed] + alpha * center_penalty + beta * repul + gamma *l2_penalty
                print(f"epoch {query}, seed {seed}:")
                print(f"center penalty = {center_penalty}, repul penalty = {repul}, l2 distance = {l2_penalty}")
                print(f"conf = {conf[0][seed]}")
                print(f"angle = {angle[0][seed]}, iou = {iou[0][seed]}")
                print(f"loss = {loss[0][seed]}")
                # 更新P_best
                if loss[0][seed] < loss_p[0][seed]:  
                    P_best[seed] = population[seed]
                    loss_p[0][seed] = loss[0][seed] 
                    conf_p[0][seed] = conf[0][seed]  
                    angle_p[0][seed] = angle[0][seed]
                    iou_p[0][seed] = iou[0][seed]
                    asr_p[0][seed] = asr[0][seed]             
                
                # 更新G_best
                if loss[0][seed] < loss_G:
                    G_best[0] = population[seed]
                    loss_G = loss[0][seed] 
                    conf_G = conf[0][seed]    
                    angle_G = angle[0][seed]
                    iou_G = iou[0][seed]
                    asr_G = asr[0][seed]
                    best_images = images
                    save_images("./output", "tempA02", best_images)  
                    print(f'当前平均置信度：{conf_G}, loss = {loss_G}, angle = {angle_G}, iou = {iou_G}, asr = {asr_G}')

            for seed in range(0, seeds):
                for i in range(N * dim_patch):
                    V[seed][i] = omega * V[seed][i] + c1 * r1 * (
                                P_best[seed][i] - population[seed][i]) + c2 * r2 * (
                                          G_best[0][i] - population[seed][i])
                    population[seed][i] = population[seed][i] + V[seed][i]
            population = clip(population, xmin, xmax, ymin, ymax, zmin, zmax)
            self.process.append([G_best[0].copy(), float(conf_G), float(loss_G)])
        # 完成优化，调用completion_procedure保存结果
        self.completion_procedure(G_best[0], conf_G, loss_G, angle_G, iou_G, asr_G, best_images)
        print(f'最终攻击成功率：{asr_G}, 最终平均置信度：{conf_G}, 最终损失：{loss_G}')
        return       

        

        