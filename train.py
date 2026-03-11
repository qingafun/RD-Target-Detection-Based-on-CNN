import mindspore
import mindspore.nn as nn
import mindspore.dataset as ds
from mindspore import value_and_grad, save_checkpoint, ops
import numpy as np
import os

from init_generation import clear_output_dir

mindspore.set_context(mode=mindspore.PYNATIVE_MODE, device_target="Ascend")

DATA_PATH = "./train"
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EPOCHS = 50

class Dataset:
    def __init__(self, data_dir):
        self.input_dir = os.path.join(data_dir, "inputs")
        self.label_dir = os.path.join(data_dir, "labels")
        self.files = sorted([f for f in os.listdir(self.input_dir) if f.endswith('.npy')])

    def __getitem__(self, idx):
        fname = self.files[idx]
        # in_data : (32, 256, 128)
        in_data = np.load(os.path.join(self.input_dir, fname)).astype(np.float32)
        # la_data : (256, 128, 2)
        la_data = np.load(os.path.join(self.label_dir, fname)).astype(np.float32)

        # 标准化
        in_data = (in_data - np.mean(in_data)) / (np.std(in_data) + 1e-5)

        la_data = np.transpose(la_data, (2, 0, 1))

        return in_data, la_data

    def __len__(self):
        return len(self.files)
    
def create_loader(data_path, batch_size, shuffle=True):
    dataset_gen = Dataset(data_path)
    
    dataset = ds.GeneratorDataset(
        source=dataset_gen, 
        column_names=["input", "label"], 
        shuffle=shuffle
    )
    
    dataset = dataset.batch(batch_size, drop_remainder=True)
    
    return dataset

class RadarDetector(nn.Cell):
    def __init__(self):
        super(RadarDetector, self).__init__()
        
        # Encoder
        self.enc1 = nn.SequentialCell([
            nn.Conv2d(32, 64, kernel_size=3, pad_mode='pad', padding=1, has_bias=True),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # -> (64, 128, 64)
        ])
        self.enc2 = nn.SequentialCell([
            nn.Conv2d(64, 128, kernel_size=3, pad_mode='pad', padding=1, has_bias=True),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # -> (128, 64, 32)
        ])

        # Decoder
        self.dec1 = nn.Conv2dTranspose(128, 64, kernel_size=2, stride=2, has_bias=True) # -> (64, 128, 64)
        self.dec2 = nn.Conv2dTranspose(64, 32, kernel_size=2, stride=2, has_bias=True) # -> (32, 256, 128)
        
        self.final_conv = nn.Conv2d(32, 2, kernel_size=3, pad_mode='pad', padding=1, has_bias=True)

    def construct(self, x):
        x = self.enc1(x)
        x = self.enc2(x)
        x = ops.ReLU()(self.dec1(x))
        x = ops.ReLU()(self.dec2(x))
        out = self.final_conv(x)
        
        heatmap = ops.sigmoid(out[:, 0:1, :, :])
        angle = ops.tanh(out[:, 1:2, :, :]) # 归一化
        
        return ops.concat((heatmap, angle), axis=1)

class MultiLoss(nn.Cell):
    """
    Heatmap: 加权 MSE
    Angle: 掩码 MSE
    """
    def __init__(self, pos_weight=100.0, angle_weight=20.0):
        super(MultiLoss, self).__init__()
        self.pos_weight = pos_weight
        self.angle_weight = angle_weight

    def construct(self, pred, label):
        pred_heat = pred[:, 0, :, :]
        pred_angle = pred[:, 1, :, :]
        label_heat = label[:, 0, :, :]
        label_angle = label[:, 1, :, :]

        weight = 1.0 + (self.pos_weight - 1.0) * label_heat
        loss_heat = ops.mean(weight * ((pred_heat - label_heat) ** 2))

        mask = ops.cast(label_heat > 0.1, mindspore.float32)
        loss_angle = ops.sum(((pred_angle - label_angle) ** 2) * mask) / (ops.sum(mask) + 1e-6)

        return loss_heat + self.angle_weight * loss_angle

def train():
    dataset = create_loader(DATA_PATH, BATCH_SIZE)
    net = RadarDetector()
    loss_fn = MultiLoss(pos_weight=100.0, angle_weight=20.0)
    optimizer = nn.Adam(net.trainable_params(), learning_rate=LEARNING_RATE)

    def forward_fn(data, label):
        pred = net(data)
        loss = loss_fn(pred, label)
        return loss

    grad_fn = value_and_grad(forward_fn, None, optimizer.parameters)
    net.set_train()

    print("Training started!")

    clear_output_dir("./checkpoints")
    if not os.path.exists("./checkpoints"):
        os.makedirs("./checkpoints")

    for epoch in range(EPOCHS):
        total_loss = 0.0
        step = 0
        
        for data, label in dataset.create_tuple_iterator():
            loss, grads = grad_fn(data, label)
            optimizer(grads)
            
            total_loss += loss.asnumpy()
            step += 1
            
        avg_loss = total_loss / step
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.6f}")
        
        if epoch + 1 == EPOCHS:
            ckpt_name = "./checkpoints/final.ckpt"
            save_checkpoint(net, ckpt_name)

    print("Training completed!")

if __name__ == "__main__":
    train()