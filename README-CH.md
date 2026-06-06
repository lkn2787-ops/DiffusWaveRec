# DiffusionWaveRec — 基于条件扩散网络的弱监督PMT波形模拟与重建

[![arXiv](https://img.shields.io/badge/arXiv-2602.05767v1-b31b1b)](https://arxiv.org/abs/2602.05767v1)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.11%2B-orange)](https://www.tensorflow.org/)

**DiffusionWaveRec** 提出了一种基于**双向条件扩散网络**的弱监督 PMT 波形模拟与
重建方法。该方法无需逐样本 ground-truth PE 标签——仅需原始波形和粗略的初始 PE
估计——通过交替训练两个方向的条件扩散模型，迭代优化波形生成和光子计数的精度。

> 📄 已发表于 arXiv — [2602.05767v1](https://arxiv.org/abs/2602.05767v1)

---

## 核心创新

| 挑战 | DiffusionWaveRec 解决方案 |
|------|--------------------------|
| 真实实验中无 ground-truth PE 标签 | 条件扩散模型 + 迭代自优化 |
| 纳秒窗口内多光子重叠难以分辨 | 双向 DFA（PE→波形）↔ DFB（波形→PE） |
| 初始粗略标签噪声大、不完整 | 每轮迭代用 DFB 改进的标签替换旧标签 |

### 迭代优化循环

```
粗略PE标签 ──→ [DFA: PE→波形生成] ──→ 合成波形
                                        │
                                        ▼
更优PE标签 ←── [DFB: 波形→PE重建] ←────┘
      │
      └──→ 反馈至下一轮 DFA（DFA2 → DFB2 → ...）
```

### 关键实验结果

| 指标 | 结果 |
|------|------|
| 归一化 PE 计数分辨率（1–5 PE） | 达到全监督的 **99%** |
| 时序分辨率 | 达到全监督的 **80%** |
| 训练要求 | 无需 ground-truth PE 标签 |

---

## 快速开始

### 安装

```bash
git clone https://github.com/your-username/diffwave.git
cd diffwave
pip install -r requirements.txt
pip install -e .
```

### 5 分钟演示

```python
from diffwave import GaussianDiffusion, DiffusionModel, build_unet
from diffwave.data import load_waveform_dataset, create_dataset

# 加载数据
waveforms, labels = load_waveform_dataset("data/waveforms.txt", "data/labels.txt")
train_ds, val_ds = create_dataset(waveforms, labels, batch_size=256)

# 构建 DFA 模型（PE → 波形生成）
network = build_unet(waveform_length=1000, waveform_channels=1)
ema = build_unet(waveform_length=1000, waveform_channels=1)
ema.set_weights(network.get_weights())

gdf = GaussianDiffusion(timesteps=200)
model = DiffusionModel(network, ema, timesteps=200, gdf_util=gdf)
model.compile(optimizer="adam")

model.fit(train_ds, validation_data=val_ds, epochs=50)

# 生成新波形
labels_cond = labels[:10].reshape(10, 1000, 1)
generated = model.generate_images(10, labels_cond, waveform_length=1000)
```

完整端到端迭代流水线请参见 [`examples/quickstart.py`](examples/quickstart.py)。

---

## 项目结构

```
diffwave/
├── README.md                    # 英文文档
├── README-CH.md                 # 中文文档（本文件）
├── requirements.txt             # Python 依赖
├── setup.py                     # 安装脚本
├── LICENSE                      # MIT 开源协议
│
├── diffwave/                    # Python 主包
│   ├── __init__.py              # 公共 API
│   ├── unet.py                  # UNet 架构
│   ├── diffusion.py             # GaussianDiffusion + DiffusionModel
│   ├── data.py                  # 数据加载与 tf.data 流水线
│   ├── labels.py                # 标签生成工具
│   ├── preprocessing.py         # 波形滤波与初始标签提取
│   └── evaluation.py            # 光子序列评估指标
│
├── scripts/                     # 命令行入口
│   ├── train.py                 # 训练 DFA 或 DFB 模型
│   ├── generate.py              # 生成波形（单标签模式）
│   ├── batch_generate.py        # 批量生成（下一轮训练数据）
│   └── preprocess_data.py       # 完整预处理流水线
│
└── examples/
    └── quickstart.py            # 端到端迭代训练演示
```

---

## 方法论

### 条件扩散模型

本框架使用**两个方向相反的条件扩散模型**：

**DiffusionA (DFA)** — PE 序列 → 波形生成：
- 输入：高斯噪声，以 PE 击中时间标签为条件
- 输出：符合给定 PE 分布的真实 PMT 波形
- 学习从光子到达时间到波形形状的映射

**DiffusionB (DFB)** — 波形 → PE 序列重建：
- 输入：高斯噪声，以波形数据为条件
- 输出：PE 击中时间序列（光子计数）
- 学习去卷积重叠的单光电子脉冲

两个模型共享相同的 **1D UNet 架构**（时间条件残差块 + 深层自注意力 +
跨模态条件输入），DFA 和 DFB 的唯一区别在于哪个模态作为目标、哪个作为条件。

### 迭代自优化

1. **第1轮**：粗略 PE 标签（双边滤波提取）→ **DFA1** → 合成波形 → **DFB1** → 改进标签
2. **第2轮**：DFB1 标签 → **DFA2** → 更优波形 → **DFB2** → 更好的标签
3. **第N轮**：重复至 PE 计数分辨率收敛

每轮以上一轮的输出为输入，逐步优化波形生成质量和重建精度。

---

## 使用方法

### 1. 预处理原始数据

```bash
python scripts/preprocess_data.py \
    --input_file raw_waveforms.txt \
    --method bilateral \
    --output_dir ./processed/
```

### 2. 训练 DFA1（PE → 波形）

```bash
python scripts/train.py \
    --mode DFA \
    --waveform_file ./processed/filtered_waveforms.txt \
    --label_file ./processed/initial_labels.txt \
    --exp_name DFA1 \
    --epochs 50 --batch_size 256
```

### 3. 生成合成波形

```bash
python scripts/generate.py \
    --weight_file DFA1/checkpoints/epoch_50.weights.h5 \
    --label_type file \
    --label_file labels.txt \
    --num_samples 600000 \
    --output_dir ./generated_waveforms/
```

### 4. 训练 DFB1（波形 → PE）

```bash
python scripts/train.py \
    --mode DFB \
    --waveform_file ./generated_waveforms/diffusion_output.txt \
    --label_file labels.txt \
    --exp_name DFB1 \
    --epochs 50 --batch_size 256
```

### 5. 迭代（DFA2, DFB2, ...）

将初始标签替换为 DFB1 的预测结果，重复步骤 2–4。

---

## API 参考

### 模型

| 函数 | 说明 |
|------|------|
| `build_unet(waveform_length, waveform_channels, widths, ...)` | 构建 1D 条件 UNet |
| `GaussianDiffusion(beta_start, beta_end, timesteps)` | DDPM 扩散调度 |
| `DiffusionModel(network, ema_network, timesteps, gdf_util)` | 训练 + 推理封装 |

### 数据处理

| 函数 | 说明 |
|------|------|
| `load_waveform_dataset(waveform_path, label_path)` | 从文本文件加载波形和标签 |
| `create_dataset(waveforms, labels, batch_size, val_split)` | 构建 tf.data 流水线 |
| `LossHistoryCallback(save_dir)` | 记录损失并绘制曲线 |

### 标签

| 函数 | 说明 |
|------|------|
| `extract_time_distribution(waveforms, threshold)` | 单 PE 击中时间分布 |
| `generate_labels_from_distribution(time_dist, num_labels, ...)` | 合成标签数据集 |
| `create_labels(label_type, num_samples, ...)` | 推理用简单标签 |

### 预处理

| 函数 | 说明 |
|------|------|
| `apply_bilateral_filter(waveforms)` | 双边滤波去噪 |
| `compute_noise_threshold(waveforms)` | 基线噪声与阈值估计 |
| `make_labels(waveforms, threshold)` | 寻峰法标签提取 |

### 评估

| 函数 | 说明 |
|------|------|
| `compute_classification_metrics(truth, pred)` | 精确率、召回率、F1、IoU |
| `plot_photon_count_confusion(truth, pred, save_path)` | PE 计数混淆矩阵 |
| `plot_first_hit_comparison(truth, pred, save_dir)` | 按 PE 类别的时序分辨率 |

---

## 依赖环境

- Python ≥ 3.8
- TensorFlow ≥ 2.11
- NumPy, SciPy, scikit-learn
- Matplotlib, Seaborn（可视化）
- OpenCV (`opencv-python`，可选——用于双边滤波）
- h5py

```bash
pip install -r requirements.txt
```

---

## 研究背景

光电倍增管（PMT）广泛应用于粒子物理实验（如 **JUNO** 实验）。PMT 波形重建的
精度直接影响探测器的分辨率。当多个光子在纳秒级窗口内到达时，分辨单个光电子
极具挑战性。

监督深度学习性能卓越，但需要真实数据中无法获得的 ground-truth PE 标签。
DiffusionWaveRec 弥合了这一鸿沟：仅使用原始波形和粗略初始估计，即可达到
**全监督 99% 的 PE 计数分辨率**和 **80% 的时序分辨率**——无需逐样本标签。

---

## 引用

```bibtex
@article{DiffusionWaveRec2026,
  title     = {PMT Waveform Simulation and Reconstruction with
               Conditional Diffusion Network},
  journal   = {arXiv preprint},
  eprint    = {2602.05767v1},
  year      = {2026}
}
```

**相关资源：**
- DDPM: Ho et al., *"Denoising Diffusion Probabilistic Models"*, NeurIPS 2020
- [JUNO 实验](https://www.juno.ihep.ac.cn/)

---

## 许可

本项目采用 [MIT License](LICENSE) 开源协议。
