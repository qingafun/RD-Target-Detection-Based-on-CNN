import numpy as np
import matplotlib.pyplot as plt
import mindspore
import mindspore.dataset as ds
from mindspore import load_checkpoint, load_param_into_net
from scipy.ndimage import maximum_filter
import os

from train import RadarDetector, Dataset
from verify32 import get_physical_values

def extract_peaks_with_angle(output, threshold=0.3):
    """
    从模型输出提取 [r_idx, v_idx, angle_norm]
    output 形状: (Channel, Range, Doppler)
    """
    heatmap = output[0]
    angle_map = output[1]
    # 使用 size=7 抑制长物体的多重检测
    mask = (heatmap == maximum_filter(heatmap, size=7))
    coords = np.argwhere((heatmap > threshold) & mask)
    
    results = []
    for r, v in coords:
        results.append([r, v, angle_map[r, v]])
    return np.array(results) if results else np.empty((0, 3))

def run_scatter_evaluation(ckpt_path, val_dir="./val"):
    net = RadarDetector()
    param_dict = load_checkpoint(ckpt_path)
    load_param_into_net(net, param_dict)
    net.set_train(False)

    dataset_gen = Dataset(val_dir)
    val_loader = ds.GeneratorDataset(dataset_gen, column_names=["input", "label"]).batch(1)
    total_gt_count = 0      # 场景中总共存在的 GT 目标
    true_positives = 0      # 成功匹配上的目标
    total_pred_count = 0    # 模型预测出的总目标数
    gt_ranges, pred_ranges = [], []
    gt_vels, pred_vels = [], []
    gt_angles, pred_angles = [] , []
    
    for data, label in val_loader.create_tuple_iterator():
        pred = net(data).asnumpy()[0]
        gt = label.asnumpy()[0]
        
        # 提取目标点
        p_objs = extract_peaks_with_angle(pred, threshold=0.3)
        g_objs = extract_peaks_with_angle(gt, threshold=0.5)

        total_gt_count += len(g_objs)
        total_pred_count += len(p_objs)

        matched_preds = set()
        for g in g_objs:
            if len(p_objs) == 0: continue
            
            # 计算距离
            dists = np.linalg.norm(p_objs[:, :2] - g[:2], axis=1)
            idx = np.argmin(dists)
            
            if dists[idx] < 5.0 and idx not in matched_preds:
                true_positives += 1
                matched_preds.add(idx)
            
                g_r, g_v, g_a = get_physical_values(g[0], g[1], g[2])
                p_r, p_v, p_a = get_physical_values(p_objs[idx][0], p_objs[idx][1], p_objs[idx][2])
                
                gt_ranges.append(g_r)
                pred_ranges.append(p_r)
                gt_vels.append(g_v)
                pred_vels.append(p_v)
                gt_angles.append(g_a)
                pred_angles.append(p_a)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))

    # 距离散点图
    ax1.scatter(gt_ranges, pred_ranges, alpha=0.4, c='royalblue', s=15)
    ax1.plot([0, 100], [0, 100], 'r--', lw=2)
    ax1.set_title(f'Range Regression (Samples: {len(gt_ranges)})')
    ax1.set_xlabel('Actual Range (m)')
    ax1.set_ylabel('Predicted Range (m)')
    ax1.grid(True, linestyle=':', alpha=0.6)

    # 速度散点图
    ax2.scatter(gt_vels, pred_vels, alpha=0.4, c='seagreen', s=15)
    ax2.plot([-20, 20], [-20, 20], 'r--', lw=2)
    ax2.set_title('Velocity Regression')
    ax2.set_xlabel('Actual Velocity (m/s)')
    ax2.set_ylabel('Predicted Velocity (m/s)')
    ax2.grid(True, linestyle=':', alpha=0.6)

    # 角度散点图
    ax3.scatter(gt_angles, pred_angles, alpha=0.4, c='darkorange', s=15)
    ax3.plot([-60, 60], [-60, 60], 'r--', lw=2)
    ax3.set_title('Angle Regression')
    ax3.set_xlabel('Actual Angle (deg)')
    ax3.set_ylabel('Predicted Angle (deg)')
    ax3.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    save_path = './evaluation_results.png'
    plt.savefig(save_path, dpi=150)
    print(f"Finished！Matched Targets: {len(gt_ranges)}")
    recall = (true_positives / total_gt_count * 100) if total_gt_count > 0 else 0
    precision = (true_positives / total_pred_count * 100) if total_pred_count > 0 else 0
    print(f"GT: {total_gt_count}")
    print(f"Pred: {total_pred_count}")
    print(f"TP: {true_positives}")
    print(f"Miss: {total_gt_count - true_positives}")
    print(f"Recall: {recall:.2f}%")
    print(f"Precision: {precision:.2f}%")

if __name__ == "__main__":
    ckpt = "./checkpoints/final.ckpt"
    run_scatter_evaluation(ckpt)