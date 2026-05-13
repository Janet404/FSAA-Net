import cv2
import numpy as np
import h5py
import os
from tqdm import tqdm

# --- 1. 路径设置 ---
# 根据你的描述，指向 HDF 文件所在位置
file_path = "Dataset/CREMI/train/C/sample_C_20160501.hdf"
output_dir = "Prediction/train/sample_C_20160501/get_interpolated_results"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)


# --- 2. 核心插值函数 (保持原逻辑不变) ---
def make_prediction(reference_image, flow):
    height, width = flow.shape[:2]
    map_x = np.tile(np.arange(width), (height, 1))
    map_y = np.swapaxes(np.tile(np.arange(height), (width, 1)), 0, 1)
    map_xy = (flow + np.dstack((map_x, map_y))).astype('float32')
    return cv2.remap(src=reference_image,
                     map1=map_xy,
                     map2=None,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


# --- 3. 读取 HDF 并处理 ---
with h5py.File(file_path, 'r') as f:
    # CREMI 数据通常在 'volumes/raw'，请根据 HDFView 确认路径
    # 这里的 raw 数据维度通常是 (Z, Y, X)
    raw_data = f['volumes/raw']
    z_dim = raw_data.shape[0]

    print(f"数据加载成功，总切片数: {z_dim}")

    # 我们需要 img1 (z), img3 (z+2) 来生成 inter_2 (z+1)
    # 所以遍历范围是 0 到 z_dim - 3
    for z in tqdm(range(z_dim - 2)):
        # 直接从 HDF 中切片读取
        img_1 = raw_data[z].astype(np.uint8)
        img_3 = raw_data[z + 2].astype(np.uint8)

        # 准备光流
        forward_flow = np.zeros((img_1.shape[0], img_1.shape[1], 2), dtype=np.float32)
        backward_flow = np.zeros((img_1.shape[0], img_1.shape[1], 2), dtype=np.float32)

        # 计算光流
        forward_flow = cv2.calcOpticalFlowFarneback(
            prev=img_3, next=img_1, flow=forward_flow, pyr_scale=0.5, levels=3, winsize=33,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW |
                                                          cv2.OPTFLOW_FARNEBACK_GAUSSIAN)

        backward_flow = cv2.calcOpticalFlowFarneback(
            prev=img_1, next=img_3, flow=backward_flow, pyr_scale=0.5, levels=3, winsize=33,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW |
                                                          cv2.OPTFLOW_FARNEBACK_GAUSSIAN)

        # 预测并合成中间帧
        prev_prediction = make_prediction(reference_image=img_1, flow=forward_flow * 0.5)
        next_prediction = make_prediction(reference_image=img_3, flow=backward_flow * 0.5)

        interpolation_image = (prev_prediction * 0.5 + next_prediction * 0.5).astype(np.uint8)

        # 保存结果 (存为 PNG 以便检查)
        inter_name = f'slice_{str(z + 1).zfill(3)}_inter.png'
        cv2.imwrite(os.path.join(output_dir, inter_name), interpolation_image)

print(f"处理完成，结果保存在: {output_dir}")