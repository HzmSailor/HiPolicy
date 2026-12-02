# HiPolicy

[English](README.md) | 简体中文

**HiPolicy: Hierarchical Multi-frequency Action Chunking for Policy Learning — ECCV 2026**

本仓库提供 HiPolicy 的仿真实现，支持 RoboTwin V1、V2 上的 **DP + HiPolicy**（RGB 观测）和 **DP3 + HiPolicy**（点云观测）。[项目主页](https://hipolicy.github.io/)

[安装](#环境安装) · [训练](#数据采集转换与训练) · [评估](#检查点评估与熵引导执行) · [短流程试运行](#短流程试运行) · [许可证](#许可证与致谢) · [Citation](#citation)

## 目录结构

以下路径均相对于仓库根目录：

```text
policy/diffusion_policy/       # DP 共享实现，保留原始导入路径
policy/diffusion_policy_3d/    # DP3 共享实现，保留原始导入路径
policy/hipolicy_compat/        # V1/V2 数据集与训练器兼容实现
benchmarks/robotwin_v1/        # V1 仿真、任务、采集与转换
benchmarks/robotwin_v2/        # V2 仿真、任务、语言描述与资产配置
configs/                      # 四条 14 维训练配置
execution/                    # 命令行、检查点加载与熵引导执行
scripts/                      # 命令行入口、环境与资产工具
requirements/                 # 两个基准各自的依赖列表
```

DP 对两个基准原本不同的计算保留显式分支，包括 ImageNet 常量缓冲区及损失返回值；DP3 共享同一网络实现。每个进程只运行一个基准，并为 V1、V2 分别建立环境。

## 环境安装

### 基础环境与版本选择

仿真使用 Linux、Python 3.8、NVIDIA GPU、兼容的 CUDA 12.1 工具链、Vulkan 和 FFmpeg。先确认 `nvidia-smi`、`vulkaninfo` 正常工作，驱动支持 SAPIEN 光线追踪。

系统和仿真依赖可参考对应版本的 RoboTwin 官方方案：

- [RoboTwin V1 官方安装说明](https://github.com/RoboTwin-Platform/RoboTwin/blob/65a6f5bb74794ba193c6bf17d8eae3b74fc2df70/INSTALLATION.md)。
- [本项目所沿用的旧版 V2 官方安装脚本](https://github.com/RoboTwin-Platform/RoboTwin/blob/8be921a6de6100c11efcabebfd0c88e0d29d6ada/script/_install.sh)。

同时保留本仓库的策略依赖约束，不要直接替换为最新版 RoboTwin 的整套环境。PyTorch/torchvision 固定为 `2.4.1/0.19.1`，diffusers 为 `0.11.1`；Zarr 2、numcodecs、NumPy、OpenCV 和 MoviePy 的约束用于保持现有接口兼容。Numba `0.56.4` 要求 NumPy `<1.24`，与最新 V2 方案中的 NumPy `1.26.4` 不能同时满足。

先取得代码并进入仓库目录。后续命令均从这里运行：

```bash
git clone https://github.com/HzmSailor/HiPolicy.git
cd HiPolicy
HIPOLICY_ROOT="$PWD"

sudo apt install libvulkan1 mesa-vulkan-drivers vulkan-tools ffmpeg unzip
```

### RoboTwin V1

```bash
conda create -n hipolicy-v1 python=3.8
conda activate hipolicy-v1
python -m pip install 'pip>=22,<25'
python -m pip install -r requirements/robotwin_v1.txt
python -m pip install -e .
python scripts/patch_sim_dependencies.py --benchmark robotwin_v1
```

使用 [RoboTwin V1 官方提供的精简 PyTorch3D](https://github.com/RoboTwin-Platform/RoboTwin/tree/65a6f5bb74794ba193c6bf17d8eae3b74fc2df70/third_party/pytorch3d_simplified)。以下命令固定其公开源码版本：

```bash
mkdir -p third_party
git clone --branch RoboTwin-1.0 https://github.com/RoboTwin-Platform/RoboTwin.git third_party/robotwin-v1
git -C third_party/robotwin-v1 checkout 65a6f5bb74794ba193c6bf17d8eae3b74fc2df70
python -m pip install -e third_party/robotwin-v1/third_party/pytorch3d_simplified --no-build-isolation
```

### RoboTwin V2

另建并激活 Python 3.8 环境 `hipolicy-v2`，使用 `requirements/robotwin_v2.txt` 安装策略依赖，并将补丁命令中的基准换为 `--benchmark robotwin_v2`。然后安装 V2 的点云与规划扩展：

```bash
python -m pip install 'git+https://github.com/facebookresearch/pytorch3d.git@stable'
git clone https://github.com/NVlabs/curobo.git benchmarks/robotwin_v2/envs/curobo
python -m pip install -e benchmarks/robotwin_v2/envs/curobo --no-build-isolation
```

## 下载仿真资产

在对应环境中下载所需基准的资产：

```bash
python scripts/download_assets.py --benchmark robotwin_v1
python scripts/download_assets.py --benchmark robotwin_v2
```

下载工具使用 Hugging Face 数据集 `ZanxinChen/RoboTwin_asset` 和 `TianxingChen/RoboTwin2.0`。

检查对应环境的渲染功能：

```bash
python scripts/hipolicy.py render --benchmark robotwin_v1 --policy dp --task block_hammer_beat
python scripts/hipolicy.py render --benchmark robotwin_v2 --policy dp3 --task place_bread_basket
```

## 数据采集、转换与训练

先激活对应环境，再从下表选择一条路线。`--policy` 同时决定观测模态和训练实现。

| 路线 | `BENCHMARK` | `POLICY` | 示例 `TASK` | 环境 |
| --- | --- | --- | --- | --- |
| V1 DP + HiPolicy | `robotwin_v1` | `dp` | `block_hammer_beat` | `hipolicy-v1` |
| V1 DP3 + HiPolicy | `robotwin_v1` | `dp3` | `block_hammer_beat` | `hipolicy-v1` |
| V2 DP + HiPolicy | `robotwin_v2` | `dp` | `place_bread_basket` | `hipolicy-v2` |
| V2 DP3 + HiPolicy | `robotwin_v2` | `dp3` | `place_bread_basket` | `hipolicy-v2` |

以下示例使用 Bash 数组语法，在仓库根目录运行：

```bash
HIPOLICY_ROOT="$PWD"
BENCHMARK=robotwin_v1
POLICY=dp
TASK=block_hammer_beat
DATA_ROOT="$HIPOLICY_ROOT/data"
OUTPUT_ROOT="$HIPOLICY_ROOT/outputs"

COMMON=(--benchmark "$BENCHMARK" --policy "$POLICY" --task "$TASK"
        --camera D435 --task-config demo_randomized --episodes 100 --seed 0
        --gpus 0 --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT")

python "$HIPOLICY_ROOT/scripts/hipolicy.py" collect "${COMMON[@]}"
python "$HIPOLICY_ROOT/scripts/hipolicy.py" convert "${COMMON[@]}"
python "$HIPOLICY_ROOT/scripts/hipolicy.py" train   "${COMMON[@]}"
```

使用绝对脚本路径后，可从任意目录调用。加 `--dry-run` 可在不导入仿真器的情况下查看解析后的路径；完整参数见 `python scripts/hipolicy.py --help`。

数据与输出按基准、策略分开存放：

```text
data/<benchmark>/<policy>/raw/<task>_<camera>_pkl/          # V1 原始数据
data/<benchmark>/<policy>/raw/<task>/<task-config>/data/   # V2 原始数据
data/<benchmark>/<policy>/processed/<task>_<setting>_100.zarr
outputs/<benchmark>/<policy>/<task>/<setting>/demos100/seed0/checkpoints/<epoch>.ckpt
```

其中 `<setting>` 对 V1 为相机型号 `D435`，对 V2 为任务配置。转换器拒绝覆盖已有数据集：先在临时同级目录写入并检查 episode 边界和数组形状，成功后才发布结果；失败可重试，无需删除原始数据。

## 训练配置

| 设置 | DP + HiPolicy | DP3 + HiPolicy |
| --- | --- | --- |
| 训练 epoch | 600 | 3,000 |
| 每进程 batch size | 128 | 128 |
| AdamW 学习率 | `1e-4` | `1e-4` |
| AdamW betas / weight decay | `[0.9, 0.999]` / `1e-6` | `[0.9, 0.999]` / `1e-6` |
| 调度器 / 推理步数 | DDPM / 100 | DDPM / 100 |
| 预测目标 | `epsilon` | `sample`，沿用原实现 |
| 扩散时间步嵌入维数 | 128 | 64，保持检查点兼容 |
| 动作 / 状态维数 | 14 / 14 | 14 / 14 |

## 检查点评估与熵引导执行

使用与检查点来源一致的基准和策略，并指定实际文件路径：

```bash
CHECKPOINT=/path/to/epoch.ckpt

# 默认：采样一次，执行短尺度的 8 步动作块。
python "$HIPOLICY_ROOT/scripts/hipolicy.py" evaluate "${COMMON[@]}" \
  --checkpoint "$CHECKPOINT" --eval-episodes 100

# 熵引导：在模型批次内并行采样 100 个候选。
python "$HIPOLICY_ROOT/scripts/hipolicy.py" evaluate "${COMMON[@]}" \
  --checkpoint "$CHECKPOINT" --eval-episodes 100 --entropy-guidance
```

## 短流程试运行

完整训练前，可先使用少量采集数据及独立的数据、输出目录。将上文 `COMMON` 的示范数和任务设置改为实际使用的值，再运行：

```bash
python scripts/hipolicy.py train "${COMMON[@]}" \
  --set training.num_epochs=1 --set training.checkpoint_every=1 \
  --set training.max_train_steps=1 --set training.max_val_steps=1
```

用生成的 `1.ckpt` 执行 `evaluate --eval-episodes 1`，分别关闭和开启 EG，检查视频、解析配置、检查点加载和 episode 完成情况。

## 许可证与致谢

HiPolicy 采用 [MIT 许可证](LICENSE)。本发布包含以下上游项目的代码，并保留其版权声明；四个项目共用的 MIT 授权及免责声明正文见 LICENSE：

| 上游项目 | 版权方 | 许可文本 |
| --- | --- | --- |
| [RoboTwin V1](https://github.com/RoboTwin-Platform/RoboTwin) | Copyright (c) 2024 Tianxing Chen (陈天行) | [MIT](LICENSE) |
| [RoboTwin V2](https://github.com/RoboTwin-Platform/RoboTwin) | Copyright (c) 2025 Tianxing Chen (陈天行) | [MIT](LICENSE) |
| [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) | Copyright (c) 2023 Columbia Artificial Intelligence and Robotics Lab | [MIT](LICENSE) |
| [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) | Copyright (c) 2024 Yanjie Ze | [MIT](LICENSE) |

另外下载的数据集、仿真资产、PyTorch3D 和 cuRobo 保留各自的上游条款和归属。

## Citation

如果本项目对你的研究有帮助，请引用 ECCV 2026 正式论文：

```bibtex
@inproceedings{zhang2026hipolicy,
  title     = {{HiPolicy}: Hierarchical Multi-frequency Action Chunking for Policy Learning},
  author    = {Zhang, Jiyao and Han, Zimu and Wang, Junhan and Wu, Xionghao and Lin, Shihong and Li, Jinzhou and Fan, Hongwei and Wu, Ruihai and Li, Dongjiang and Dong, Hao},
  booktitle = {Computer Vision -- ECCV 2026},
  series    = {Lecture Notes in Computer Science},
  volume    = {17038},
  pages     = {359--376},
  year      = {2026},
  publisher = {Springer},
  address   = {Cham},
  doi       = {10.1007/978-3-032-37447-9_20}
}
```

[ECCV 2026 官方出版版本](https://link.springer.com/chapter/10.1007/978-3-032-37447-9_20)
