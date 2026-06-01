import pyredner
import torch
import numpy as np
import scipy.integrate as integrate
from PIL import Image
import re
import math
import os
import time
import copy

# pyredner.set_use_gpu(False)
# pyredner.set_use_gpu(torch.cuda.is_available())
device = torch.device("cpu")

# 只在第一次 import simulate 时执行一次
if not hasattr(pyredner, "_redner_device_set"):
    pyredner.set_use_gpu(False)
    pyredner._redner_device_set = True   # 立个标记

# 定义材质名称到温度的映射
temperatures = {
    'MI_West_Carrier_CVN76_Main_01': 430,  # 甲板温度
    'MI_West_Carrier_CVN76_Main_02': 430,  # 船体温度
    'MI_West_Carrier_CVN76_Main_03': 520,  # 发动机温度
    'MI_West_Carrier_CVN76_Main_04': 403,  # 桅杆温度
    'Ocean': 293,                           # 海洋温度
}

def check_tensor_validity(tensor, name):
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f"⚠️ Tensor {name} contains NaN or Inf: {tensor}")
        return False
    return True

def parse_mtl_file(mtl_path):
    """
    解析 .mtl 文件，提取材质名称和 Ke 值。
    Args:
        mtl_path (str): .mtl 文件路径。
    Returns:
        dict: 材质名称到属性的映射，如 {material_name: {'Ke': (R, G, B)}}。
    """
    materials = {}
    current_material = None

    with open(mtl_path, 'r') as file:
        for line in file:
            line = line.strip()
            # 跳过空行和注释行
            if not line or line.startswith('#'):
                continue

            if line.startswith('newmtl'):
                # 开始一个新材质
                current_material = line.split()[1]
                materials[current_material] = {'Ke': (0.0, 0.0, 0.0)}  # 初始化 Ke 值
            elif current_material and line.startswith('Ke'):
                # 提取 Ke 值（忽略后续注释）
                ke_values = line.split('#')[0].split()[1:]  # 去掉注释部分并提取数值
                try:
                    ke_values = tuple(map(float, ke_values))
                    materials[current_material]['Ke'] = ke_values
                except ValueError:
                    print(f"警告：无法解析 Ke 值，行内容为：{line}")

    return materials

# 计算普朗克定律积分
def planck_integral(wavelength_min, wavelength_max, temperature):
    h = 6.626e-34  # 普朗克常数
    c = 3e8        # 光速
    k = 1.38e-23   # 玻尔兹曼常数

    def planck_function(wavelength):
        return (2 * h * c**2) / (wavelength**5) / (np.exp(h * c / (wavelength * k * temperature)) - 1)

    result, _ = integrate.quad(planck_function, wavelength_min, wavelength_max)
    return result

# 大气透射率模型
def atmospheric_transmittance(wavelength):
    # 假设在 800-1400 nm 波段透射率为 0.9
    if 800 <= wavelength <= 1400:
        return 0.9  # 透过大气的比率
    else:
        return 0.6  # 假设在其他波段透射率更低


# 生成发射纹理
def generate_emissive_texture(temperature_array, emissivity_array, wavelength_min=8e-6, wavelength_max=14e-6, size=(256, 256)):
    """
    生成发射纹理
    temperature_array: np.ndarray  -> 物体的温度数组
    emissivity_array: np.ndarray  -> 物体的发射率数组
    """
    # 计算所有温度的辐射强度
    radiation_intensity = np.array([planck_integral(wavelength_min, wavelength_max, T) for T in temperature_array])

    # 计算调整后的辐射强度
    adjusted_intensity = radiation_intensity * emissivity_array

    # 归一化
    max_intensity = max(np.max(adjusted_intensity), 1e-5)  # 确保不被零除
    adjusted_intensity = adjusted_intensity / (max_intensity )

    # 确保在 [0, 1] 范围内
    adjusted_intensity = np.clip(adjusted_intensity, 0, 1)

    # 创建纹理
    return adjusted_intensity

def simulate_infrared_scene(objects, object_center):
    """
    进行红外仿真

    参数：
    - objects: list[pyredner.Object]，从 pyredner.load_obj() 返回的对象列表
    - object_center: 相机中心
    - angle: 相机旋转角
    返回：
    - 红外仿真结果
    """
    # 先收集所有物体的温度和发射率
    temperature_list = []
    emissivity_list = []
    obj_list = []  # 存储对应的 obj，确保顺序一致  

    start_modify = time.time() 
    # 假设从材质信息中获取物体的名字
    for obj in objects:
        if obj.material is not None:
            # 根据材质对象获取名称
            material_name = obj.material.name

            # 根据材质名称分配温度
            if material_name in temperatures:
                temperature = temperatures[material_name]
            else:
                temperature = 300  # 默认温度

            # 记录数据
            temperature_list.append(temperature)
            emissivity_list.append(float(obj.light_intensity[0]))  
            obj_list.append(obj)  # 确保 obj 顺序和温度、发射率对应        

    # 计算所有物体的 Ke 值（归一化的红外发射强度）
    temperature_array = np.array(temperature_list)
    emissivity_array = np.array(emissivity_list)
    adjusted_intensity_array = generate_emissive_texture(temperature_array, emissivity_array)

    # 逐个更新 obj 的 light_intensity
    for obj, adjusted_intensity in zip(obj_list, adjusted_intensity_array):
        new_ke = torch.tensor([adjusted_intensity] * 3, dtype=torch.float32)
        # Debug 打印  
        obj.light_intensity = new_ke  

    end_modify = time.time() 
    print("计算热辐射强度耗时: {:.4f} 秒".format(end_modify - start_modify))


    # 配置相机
    camera = pyredner.automatic_camera_placement(objects, resolution=(512, 512))
    camera.up.x = 0
    camera.up.y = 1
    camera.up.z = 0
    camera.look_at = object_center
    # 创建场景
    scene = pyredner.Scene(camera=camera, objects=objects, envmap=None)
    results = []
    res = 0
    for i in range(2):
        distance = 1200.0
        camera_offset = 1e-3
        radius = 400 * (i + 1)
        for j in range(0, 360, 20):

            angle_in_radians = math.radians(j)
            camera.position = torch.tensor([
                object_center[0].item() + camera_offset + radius * math.cos(angle_in_radians),  
                object_center[1].item() + distance,  
                object_center[2].item() + radius * math.sin(angle_in_radians)
            ])         

            for i, obj in enumerate(objects):
                assert check_tensor_validity(obj.vertices, f"object_{i}.vertices")
                assert check_tensor_validity(obj.indices, f"object_{i}.indices")          

            # 获取图像数据
            # img = img.numpy()

            # 应用大气透射率模拟
            wavelengths = np.linspace(800, 1400, num=100)
            transmittance_factors = [atmospheric_transmittance(wl) for wl in wavelengths]
            average_transmittance = np.mean(transmittance_factors)
            # 渲染场景（路径追踪）
            img = pyredner.render_pathtracing(scene, alpha=False, num_samples=(4, 4), max_bounces=1)
            # 模拟路径损失
            img = (img) * average_transmittance

            img = torch.clip(img, 0, 1)
            # img = (img *255).astype(np.uint8)
            # image = Image.fromarray(img)
            # image.save(os.path.join(output_path, f'{res * 10 + 100001}.png'))
            # res = res + 1
            # 保存渲染结果
            results.append(img)
   
    return torch.stack([img.permute(2, 0, 1) for img in results], dim=0)
   
def get_ship_bounds(ship_objects):
    """获取舰船模型的边界范围"""
    ship_vertices = torch.cat([obj.vertices for obj in ship_objects], dim=0)
    ship_faces = torch.cat([obj.indices for obj in ship_objects], dim=0)  
    ship_min = torch.min(ship_vertices, dim=0).values
    ship_max = torch.max(ship_vertices, dim=0).values

    # 获取 y 轴范围
    ymin = ship_min[1]  # 原始 OBJ 的最低点
    ymax = ship_max[1] +  150 # 相机位置或原始最大值

    xmin = ship_min[0]
    xmax = ship_max[0]
    zmin = ship_min[2]
    zmax = ship_max[2]   

    return xmin, xmax, ymin, ymax, zmin, zmax

def prepare_scaled_patch(origin_patch: pyredner.Object,
                         ship_width: float,
                         ratio: float = 0.2):
    """
    返回已按比例缩放的 patch 网格 (pyredner.Object)

    Args:
        patch_obj_path : 原始 patch
        ship_width (float)  : 船体宽度 xmax - xmin
        ratio (float)      : patch 宽度占船宽比例, 例如 0.2
        device (torch.device): 计算设备
    """
    # ① 深拷贝，防止改动原对象
    patch_scaled = copy.deepcopy(origin_patch)

    # ② 计算当前 patch 宽度 (沿 X 轴)
    v = patch_scaled.vertices
    center = torch.mean(v, dim=0)
    patch_w = (v[:, 0].max() - v[:, 0].min()).item()

    # ③ 等比缩放
    scale = ratio * ship_width / patch_w
    patch_scaled.vertices = (v - center) * scale + center
    return patch_scaled
