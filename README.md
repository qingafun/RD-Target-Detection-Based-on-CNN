# RD-Target-Detection-Based-on-CNN

基于 CNN 的雷达 RD 图目标检测任务。

## 训练与验证组件
- **generate_fft.py**: RD 图生成工具，支持 16 通道 RD 谱合成。
- **init_generation.py**: 用于生成大规模合成数据集。
- **verify32.py**: 通过 Log-dB 压缩实现弱信号与杂波的可视化质检。
- **evaluate32.py**: 模型回归验证，推理评估。
