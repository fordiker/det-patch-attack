# MOS-Attack

<div align="center">

[English](readme.md) | 简体中文

**MOS-Attack: 一个可扩展的多目标对抗攻击框架**

[![CVPR](https://img.shields.io/badge/CVPR-2025-blue.svg)](https://cvpr.thecvf.com/Conferences/2025)
[![Paper](https://img.shields.io/badge/Paper-PDF-red.svg)](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_MOS-Attack_A_Scalable_Multi-objective_Adversarial_Attack_Framework_CVPR_2025_paper.pdf)
[![Python](https://img.shields.io/badge/Python-3.9+-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*MOS-Attack 的官方 PyTorch 实现 (CVPR 2025)*

</div>

---

## 📖 概述

**MOS-Attack** 是一种新颖的多目标对抗攻击框架，通过有效结合多个代理损失函数来生成强大的对抗样本。

---

## 🔧 安装

### 前置要求

- Python 3.12 或更高版本
- 支持 CUDA 的 GPU（推荐）
- [uv](https://github.com/astral-sh/uv) 包管理器

### 环境准备

```bash
# 安装 uv 包管理器
pip install uv

# 同步依赖
uv sync

# 为 ACG 攻击构建 C 扩展
cd ./RUN_ACG/src/utils/cluster_coef_c
..\\..\\..\\..\\..venv\\Scripts\\python.exe setup.py build_ext -i  # Windows
# 或
# ../../../.venv/bin/python3 setup.py build_ext -i          # Linux
```
---

## 🚀 快速开始

### 基础攻击执行

使用 YAML 配置文件运行对抗攻击：

```bash
# 在单个 CIFAR-10 模型上运行 MOS-8 攻击
uv run python run_experiments.py \
    --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml \
    --model_id Rade2021Helper_R18_extra \
    --K 5

# 使用交叉熵损失运行标准 APGD 攻击
uv run python run_experiments.py \
    --config configs/cifar10/APGD_n_restarts1_LossIdx0.yaml \
    --model_id Sehwag2021Proxy
```

> **更多命令**：批处理和不同攻击配置的其他实验命令可以在 `scripts/cifar10/` 和 `scripts/imagenet/` 目录中找到。

### 分析与可视化

分析攻击结果并识别协同损失函数模式：

```bash
# 运行自动分析以识别最优损失组合
uv run python run_analysis.py
```

此脚本将：
- 从 `results/` 目录加载攻击轨迹
- 应用稀疏优化识别有效损失函数
- 生成损失函数组合的投票统计
- 输出分析结果到 `ANALYZE/` 目录

### 目标检测攻击 MVP（YOLOv8）

仓库现已包含一个面向目标检测的 **MVP 适配版本**（基于 YOLOv8）。

安装依赖：

```bash
uv add ultralytics
```

使用配置运行：

```bash
uv run python run_experiments.py \
  --script run_attack_det.py \
  --config configs/detection/YOLOv8_MOS_MVP_coco.yaml
```

说明：
- 当前为非定向“压低检测置信度”的 MVP 基线。
- 输出基于分数下降的统计指标与图像级成功率。
- 原有分类攻击流程不受影响。

---

## 📁 项目结构

```
code/
├── core/                          # 核心攻击实现
│   ├── attacks/                   # 攻击算法 (APGD, SetAPGD 等)
│   │   ├── apgd.py               # 标准 APGD 实现
│   │   ├── set_pgd.py            # MOS 多目标攻击
│   │   └── ...                   # 其他攻击变体
│   ├── loss_funcs/               # 损失函数实现
│   │   ├── DLR.py                # Difference of Logits Ratio
│   │   ├── Marginal.py           # 基于边界的损失
│   │   ├── Loss_1.py ... Loss_4.py  # 额外损失函数
│   │   └── ...                   # 其他损失实现
│   └── data/                     # 数据工具
│
├── configs/                       # YAML 配置文件
│   ├── cifar10/                   # CIFAR-10 攻击配置
│   └── imagenet/                  # ImageNet 攻击配置
│
├── scripts/                       # 批处理执行脚本
│   ├── cifar10/                   # CIFAR-10 实验脚本
│   └── imagenet/                  # ImageNet 实验脚本
│
├── datasets/                      # 数据集存储
│   ├── cifar10/                   # CIFAR-10 数据（通过 torchvision 自动下载）
│   └── imagenet/                  # ImageNet 数据（参见下方数据集准备部分）
│
├── models/                        # 预训练鲁棒模型（通过 RobustBench 自动下载）
│   ├── cifar10/                   # CIFAR-10 鲁棒模型
│   └── imagenet/                  # ImageNet 鲁棒模型
│
├── RUN_ACG/                       # Auto-Conjugate Gradient 攻击子项目（改编自原始 ACG 仓库）
│   ├── src/                       # ACG 源代码
│   ├── res/                       # ACG 结果
│   └── running_sh/                # ACG 执行脚本
│
├── run_experiments.py             # 主实验运行器
├── run_analysis.py                # 实验后分析
├── run_attack.py                  # 直接攻击接口
├── prepare_imagenet.py            # ImageNet 数据集准备脚本
├── pyproject.toml                 # 项目依赖
├── uv.lock                        # 依赖锁文件
│
├── storage/                       # 中间存储
├── results/                       # 攻击结果（自动生成）
└── ANALYZE/                       # 分析输出（自动生成）
```

---

## 📦 数据集准备

### CIFAR-10（自动）

CIFAR-10 数据集将在首次运行实验时**自动下载**，无需手动准备。

```python
# 由 torchvision.datasets.CIFAR10 自动处理
# 下载到：./datasets/cifar10/
```

### ImageNet（需要手动准备）

ImageNet 验证集需要手动下载和准备。数据集必须组织成包含 1,000 个类别文件夹的 **PyTorch ImageFolder 格式**。

#### 方案 1：使用已组织的数据集（推荐）

如果您已有 ImageFolder 格式的 ImageNet（1,000 个类别文件夹，命名为 n01440764, n01443537 等），只需将它们放在：

```
datasets/imagenet/
├── n01440764/  (50 张 JPEG 文件)
├── n01443537/  (50 张 JPEG 文件)
├── ...
└── (共 1,000 个类别文件夹)
```

**跳转到下方的验证部分。**

#### 方案 2：从官方 ImageNet 下载准备

如果您有原始的 ImageNet 验证集 tar 文件，请按以下步骤操作：

**步骤 1：下载所需文件**

从 [ImageNet 官方网站](https://image-net.org/download.php) 下载：

1. **ILSVRC2012_img_val.tar** (~6.3 GB) - 验证图像
2. **ILSVRC2012_devkit_t12.tar.gz** (~2.5 MB) - 包含元数据的开发工具包

> **注意**：您需要在 ImageNet 网站注册账户并接受使用条款。

**步骤 2：解压文件**

```bash
# 创建临时解压目录
mkdir -p datasets/imagenet_temp
cd datasets/imagenet_temp

# 解压验证图像（50,000 张 JPEG 文件）
mkdir val
tar -xf ILSVRC2012_img_val.tar -C val/

# 解压开发工具包
tar -xzf ILSVRC2012_devkit_t12.tar.gz

# 目录结构应为：
# datasets/imagenet_temp/
# ├── val/                          (50,000 张 JPEG 文件)
# └── ILSVRC2012_devkit_t12/
#     └── data/
#         ├── meta.mat
#         └── ILSVRC2012_validation_ground_truth.txt
```

**步骤 3：组织为 PyTorch ImageFolder 格式**

```bash
# 从 code/ 根目录运行
uv run python prepare_imagenet.py
```

此脚本将：
- 从 `datasets/imagenet_temp/ILSVRC2012_devkit_t12/data/meta.mat` 读取类别元数据
- 读取验证集的真实标签
- 将 50,000 张验证图像组织到 1,000 个类别文件夹
- 输出到 `datasets/imagenet/`（PyTorch ImageFolder 格式）

**步骤 4：清理（可选）**

准备成功后，您可以删除临时目录：

```bash
rm -rf datasets/imagenet_temp
```

**预期的最终结构**：
```
datasets/imagenet/
├── n01440764/  (tench - 青鱼)
│   ├── ILSVRC2012_val_00000293.JPEG
│   ├── ILSVRC2012_val_00002138.JPEG
│   └── ... (每个类别约 50 张图片)
├── n01443537/  (goldfish - 金鱼)
│   ├── ILSVRC2012_val_00000022.JPEG
│   └── ...
└── ... (共 1,000 个类别文件夹)
```

#### 验证

准备完成后，验证数据集是否就绪：

```bash
# 检查类别文件夹数量（应为 1,000）
ls datasets/imagenet/ | grep "^n" | wc -l

# 检查图片总数（应为 50,000）
find datasets/imagenet/ -maxdepth 2 -name "*.JPEG" | wc -l

# 检查示例类别文件夹
ls datasets/imagenet/n01440764/ | head -5
```

---

## 🎛️ 配置

攻击参数在 YAML 配置文件中指定（扁平结构）。示例：

```yaml
# configs/cifar10/SetAPGD_n_starts1_K1L8.yaml

# 数据集设置
dataset: "cifar10"
batch_size: 20

# 模型设置（可通过 --model_id 覆盖）
model_id: "Rade2021Helper_R18_extra"
model_threat_model: "Linf"

# 攻击设置
use_atk: "SetAPGD"
atk_type: "Linf"
atk_eps: 0.031372549     # 8/255
atk_steps: 50
n_restarts: 1

# 损失函数设置
loss_num: 8              # 损失函数总数
K: 1                     # 每次迭代选择的损失函数数量

# APGD 特定参数
apgd_loss_idx: 0

# 日志
setpgd_loss_log: True
results_dir: "results"

# 硬件
use_cuda: True
```

### 支持的攻击方法

| 方法        | 描述                    | 配置前缀    |
| ----------- | ----------------------- | ----------- |
| **SetAPGD** | MOS 多目标攻击          | `SetAPGD_*` |
| **APGD**    | 标准 APGD 基线          | `APGD_*`    |
| **ACG**     | Auto-Conjugate Gradient | `ACG_*`     |

### 支持的损失函数

框架包含 8 种不同的损失函数：

1. **CrossEntropy (CE)**：标准分类损失
2. **DLR (Difference of Logits Ratio)**：基于边界的损失
3. **Margin Loss**：直接 logit 差异
4. **CW Loss**：Carlini-Wagner 风格损失
5. **Smooth Loss**：基于 Softmax 的平滑近似
6. **LogitDiff**：简化的 logit 差异
7. **Targeted Loss**：用于定向攻击
8. **Ensemble Loss**：组合损失变体

---

## 🔬 实验

### 复现论文结果

复现我们 CVPR 2025 论文的主要结果：

1. **运行攻击**：使用 `scripts/cifar10/` 或 `scripts/imagenet/` 中的命令在鲁棒模型上运行 MOS-8、APGD 和 ACG 攻击
2. **分析结果**：攻击完成后，运行 `uv run python run_analysis.py` 识别最优损失函数组合
3. **比较 K 值**：使用 `run_experiments.py` 中的 `--K` 参数实验不同的 K 值（1、3、5）

比较不同 K 值的示例：
```bash
# 比较 MOS 攻击的不同 K 值
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id YOUR_MODEL --K 1
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id YOUR_MODEL --K 3
uv run python run_experiments.py --config configs/cifar10/SetAPGD_n_starts1_K1L8.yaml --model_id YOUR_MODEL --K 5
```

### 自定义实验

您可以在 `configs/` 中创建自定义 YAML 配置文件，使用不同的攻击参数进行实验，并使用 `run_experiments.py` 运行。

---

## 📝 引用

如果您在研究中使用 MOS-Attack，请引用我们的论文：

```bibtex
@INPROCEEDINGS {
  11094834,
  author = { Guo, Ping and Gong, Cheng and Lin, Xi and Liu, Fei and Lu, Zhichao and Zhang, Qingfu and Wang, Zhenkun },
  booktitle = { 2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) },
  title = {{ MOS-Attack: A Scalable Multi-Objective Adversarial Attack Framework }},
  year = {2025},
  pages = {5041-5051},
  doi = {10.1109/CVPR52734.2025.00475},
  url = {https://doi.ieeecomputersociety.org/10.1109/CVPR52734.2025.00475},
  publisher = {IEEE Computer Society},
  address = {Los Alamitos, CA, USA},
  month = Jun
}

```

---

## 👥 作者

- **Ping Guo** - 香港城市大学
- **Cheng Gong** - 香港城市大学
- **Xi Lin** - 香港城市大学
- **Fei Liu** - 香港城市大学
- **Zhichao Lu** - 香港城市大学
- **Qingfu Zhang** - 香港城市大学（通讯作者：qingfu.zhang@cityu.edu.hk）
- **Zhenkun Wang** - 南方科技大学

---

## 🙏 致谢

本研究得到以下资助：
- 香港研究资助局 [GRF 项目编号 CityU11215622, CityU11212524]
- 深圳市基础研究重点项目（JCYJ20220818100005011）

感谢 [RobustBench](https://robustbench.github.io/) 团队提供的标准化鲁棒模型评估基础设施。

---

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

---

## 🔗 链接

- **论文**：[ArXiv](https://arxiv.org/abs/2501.07251)，[CVF](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_MOS-Attack_A_Scalable_Multi-objective_Adversarial_Attack_Framework_CVPR_2025_paper.pdf)
- **RobustBench**：[https://robustbench.github.io/](https://robustbench.github.io/)
- **原始 ACG 仓库**：[https://github.com/yamamura-k/ACG](https://github.com/yamamura-k/ACG)

---

## 📧 联系方式

如有问题或反馈：

- **邮箱**：pingguo5-c@my.cityu.edu.hk
- **Issues**：[GitHub Issues](https://github.com/pgg3/MOS-Attack/issues)

---

<div align="center">

**⭐ 如果您觉得这项工作有帮助，请考虑给个 star！⭐**

</div>
