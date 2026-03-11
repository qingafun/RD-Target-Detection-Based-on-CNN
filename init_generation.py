"""
初始化生成脚本
"""

import numpy as np
import os
import random
import shutil

from generate_fft import get_rd_maps

def clear_output_dir(output_dir):
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

def generate_samples(num_samples, output_dir='./train'):
    clear_output_dir(output_dir)

    input_path = os.path.join(output_dir, "inputs")
    label_path = os.path.join(output_dir, "labels")
    os.makedirs(input_path, exist_ok=True)
    os.makedirs(label_path, exist_ok=True)

    for i in range(num_samples):
        targets = []

        for _ in range(random.randint(1, 5)):
            r = random.uniform(2.0, 98.0)
            v = random.uniform(-18.0, 18.0)
            a = random.uniform(-np.pi/3, np.pi/3)

            targets.append({'range': r, 'velocity': v, 'azimuth': a})

        rd_in, rd_la = get_rd_maps(targets)

        # 保存
        file_name = f"{i:06d}.npy"
        np.save(os.path.join(input_path, file_name), rd_in)
        np.save(os.path.join(label_path, file_name), rd_la)

if __name__ == "__main__":
    # 训练集
    generate_samples(10, './1')
    print("Generation completed!")