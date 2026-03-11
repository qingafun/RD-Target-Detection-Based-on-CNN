import mindspore
import numpy as np
import matplotlib.pyplot as plt
import os
from mindspore import load_checkpoint, load_param_into_net
from scipy.ndimage import maximum_filter

from train import RadarDetector 
from init_generation import clear_output_dir

def get_physical_values(r_idx, v_idx, angle_norm):
    fs, c, fc, bandwidth = 5e6, 3e8, 77e9, 150e6
    range_bins, doppler_bins = 256, 128
    t_scan = range_bins / fs
    Slope = bandwidth / t_scan
    t_c = t_scan + 10e-6

    # 距离反推: r = (idx * fs / bins) * c / (2 * Slope)
    fb = (r_idx * fs) / range_bins
    r = (fb * c) / (2 * Slope)

    # 速度反推: v = ((v_idx - bins/2) / (bins * t_c)) * c / (2 * fc)
    fd = (v_idx - doppler_bins // 2) / (doppler_bins * t_c)
    v = (fd * c) / (2 * fc)

    # 角度还原
    angle_deg = angle_norm * 90.0
    return r, v, angle_deg

def extract_peaks_with_angle(output, threshold=0.5):
    heatmap = output[0, 0]
    angle_map = output[0, 1]
    mask = (heatmap == maximum_filter(heatmap, size=7))
    peaks = (heatmap > threshold) & mask
    coords = np.argwhere(peaks)
    results = [[r, v, angle_map[r, v]] for r, v in coords]
    return np.array(results) if results else np.empty((0, 3))

def verify(ckpt_path, val_dir="./val", save_path="./results"):
    if os.path.exists(save_path):
        existing_files = [f for f in os.listdir(save_path) if os.path.isfile(os.path.join(save_path, f))]
        if len(existing_files) >= 5:
            clear_output_dir(save_path)
    else:
        os.makedirs(save_path)

    net = RadarDetector()
    param_dict = load_checkpoint(ckpt_path)
    load_param_into_net(net, param_dict)
    net.set_train(False)

    input_dir = os.path.join(val_dir, "inputs")
    files = sorted(os.listdir(input_dir))
    test_file = files[np.random.randint(len(files))]
    raw_input = np.load(os.path.join(input_dir, test_file))
    raw_label = np.load(os.path.join(val_dir, "labels", test_file))
    
    in_data = (raw_input - np.mean(raw_input)) / (np.std(raw_input) + 1e-5)
    in_tensor = mindspore.Tensor(in_data[np.newaxis, ...], mindspore.float32)

    prediction = net(in_tensor).asnumpy()

    label_reshaped = np.transpose(raw_label, (2, 0, 1))[np.newaxis, ...]
    pred_objs = extract_peaks_with_angle(prediction, threshold=0.3)
    gt_objs = extract_peaks_with_angle(label_reshaped, threshold=0.5)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    amplitude_ant0 = np.sqrt(raw_input[0]**2 + raw_input[16]**2)
    axes[0, 0].imshow(20 * np.log10(amplitude_ant0 + 1e-6), aspect='auto', origin='lower', cmap='jet')
    for obj in gt_objs:
        axes[0, 0].scatter(obj[1], obj[0], s=100, edgecolors='white', facecolors='none', marker='o', label='GT')
    axes[0, 0].set_title(f"Input (Actual Targets: {len(gt_objs)})")
    
    im1 = axes[0, 1].imshow(prediction[0, 0], aspect='auto', origin='lower', cmap='hot', vmin=0, vmax=1)
    for obj in pred_objs:
        axes[0, 1].scatter(obj[1], obj[0], s=80, color='cyan', marker='x', label='Pred')
    axes[0, 1].set_title(f"Pred Heatmap (Detected: {len(pred_objs)})")
    fig.colorbar(im1, ax=axes[0, 1])
    
    im2 = axes[1, 0].imshow(raw_label[:, :, 1], aspect='auto', origin='lower', cmap='RdBu_r', vmin=-1, vmax=1)
    axes[1, 0].set_title("GT Angle Map")
    fig.colorbar(im2, ax=axes[1, 0])

    im3 = axes[1, 1].imshow(prediction[0, 1], aspect='auto', origin='lower', cmap='RdBu_r', vmin=-1, vmax=1)
    axes[1, 1].set_title("Pred Angle Map")
    fig.colorbar(im3, ax=axes[1, 1])

    print(f"True targets: {len(gt_objs)} | Predicted: {len(pred_objs)}")
    
    for i, obj in enumerate(pred_objs):
        r, v, a = get_physical_values(obj[0], obj[1], obj[2])
        print(f"Target {i+1}: ({obj[0]:.1f}, {obj[1]:.1f}) -> R: {r:.2f}m, D: {v:.2f}m/s, A: {a:.2f}°")

    save_fn = os.path.join(save_path, f"verify_{test_file.replace('.npy', '.png')}")
    plt.savefig(save_fn)

if __name__ == "__main__":
    verify("./checkpoints/final.ckpt", val_dir="./val")