# HiPolicy

[English](README.md) | 简体中文

**HiPolicy: Hierarchical Multi-frequency Action Chunking for Policy Learning — ECCV 2026**

本仓库提供 HiPolicy 的仿真实现，支持 RoboTwin V1、V2 上的 **DP + HiPolicy**（RGB 观测）和 **DP3 + HiPolicy**（点云观测）。[项目主页](https://hipolicy.github.io/)

开源代码位于 [`release/HiPolicy/`](release/HiPolicy/)。实现保留原始网络结构、时间采样、归一化及检查点参数名，并修复了 V1 DP 的批量数据读取和分布式梯度同步。真实机器人部署、数据集、预训练检查点及论文 PDF 不随仓库发布；评估时可提供已有的可信检查点。

[安装](#环境安装) · [训练](#数据采集转换与训练) · [评估](#检查点评估与熵引导执行) · [短流程试运行](#短流程试运行) · [许可证](#许可证与致谢) · [Citation](#citation)

## 目录结构

以下路径均相对于 `release/HiPolicy/`：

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
licenses/                     # 上游项目的完整许可证文本
```

DP 对两个基准原本不同的计算保留显式分支，包括 ImageNet 常量缓冲区及损失返回值；DP3 共享同一网络实现。每个进程只运行一个基准，并为 V1、V2 分别建立环境。

## 环境安装

### 基础环境与版本选择

仿真使用 Linux、Python 3.8、NVIDIA GPU、兼容的 CUDA 12.1 工具链、Vulkan 和 FFmpeg。先确认 `nvidia-smi`、`vulkaninfo` 正常工作，驱动支持 SAPIEN 光线追踪。

系统和仿真依赖可参考对应版本的 RoboTwin 官方方案：

- [RoboTwin V1 官方安装说明](https://github.com/RoboTwin-Platform/RoboTwin/blob/65a6f5bb74794ba193c6bf17d8eae3b74fc2df70/INSTALLATION.md)。
- [本项目所沿用的旧版 V2 官方安装脚本](https://github.com/RoboTwin-Platform/RoboTwin/blob/8be921a6de6100c11efcabebfd0c88e0d29d6ada/script/_install.sh)。

同时保留本仓库的策略依赖约束，不要直接替换为最新版 RoboTwin 的整套环境。PyTorch/torchvision 固定为 `2.4.1/0.19.1`，diffusers 为 `0.11.1`；Zarr 2、numcodecs、NumPy、OpenCV 和 MoviePy 的约束用于保持现有接口兼容。Numba `0.56.4` 要求 NumPy `<1.24`，与最新 V2 方案中的 NumPy `1.26.4` 不能同时满足。

先取得代码并进入**发布目录**。后续命令均从这里运行：

```bash
git clone https://github.com/HzmSailor/HiPolicy.git
cd HiPolicy/release/HiPolicy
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

`pytorch3d_simplified` 是源码目录名，安装后的导入名仍为 `pytorch3d`。V1 共享仿真环境会导入并使用点云最远点采样，因此 RGB 采集和评估也需要这个扩展。上述公开版本提供了明确的安装来源，但现有记录尚不能证明它与原论文实验安装的版本完全相同。使用已处理数据进行 RGB 离线训练时，不需要加载仿真器。

### RoboTwin V2

另建并激活 Python 3.8 环境 `hipolicy-v2`，使用 `requirements/robotwin_v2.txt` 安装策略依赖，并将补丁命令中的基准换为 `--benchmark robotwin_v2`。然后安装 V2 的点云与规划扩展：

```bash
python -m pip install 'git+https://github.com/facebookresearch/pytorch3d.git@stable'
git clone https://github.com/NVlabs/curobo.git benchmarks/robotwin_v2/envs/curobo
python -m pip install -e benchmarks/robotwin_v2/envs/curobo --no-build-isolation
```

V1 使用 `mplib==0.1.1`，V2 使用 `mplib==0.2.1`，不能混装在同一环境中。补丁工具会先备份依赖文件，再应用原 RoboTwin 安装方案中的修改。

V2 上述 PyTorch3D/cuRobo 命令沿用原有安装指导，并非已验证的依赖锁；原实验的精确提交版本和完整环境导出仍缺失。请按对应官方方案检查实际版本和编译兼容性。本发布尚未完成 Linux GPU 的完整安装和仿真验证。

## 下载仿真资产

在对应环境中下载所需基准的资产：

```bash
python scripts/download_assets.py --benchmark robotwin_v1
python scripts/download_assets.py --benchmark robotwin_v2
```

下载工具使用原来的 Hugging Face 数据集 `ZanxinChen/RoboTwin_asset` 和 `TianxingChen/RoboTwin2.0`。V2 解压后还会解析机器人构型配置路径。可加 `--revision DATASET_COMMIT` 固定资产快照；已有解压文件会保留，若要切换版本，应使用新的资产目录。资产和生成的绝对路径配置不会提交到 Git。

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

以下示例使用 Bash 数组语法；`HIPOLICY_ROOT` 应指向 `release/HiPolicy/`，而不是 Git 仓库根目录：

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

V2 的 `demo_clean`、`demo_randomized` 是不同任务设置，应选择与实验一致的版本。V1 使用逐任务 YAML，忽略 `--task-config`；两个基准的任务名称也不同。`--seed` 控制训练和评估，采集仍采用原有的候选种子搜索和示范种子记录方式。

CLI 显式采集 **100 条示范**，覆盖 V2 YAML 原来的 50 条默认值。DP 使用 `head_cam` RGB 和 14 维关节状态；DP3 在采集、评估时启用点云，保留原裁剪、1,024 点采样及仅 XYZ 的策略输入。任务 YAML 已启用的其他采集模态保留。V2 的语言指令生成步骤保留原随机数行为，普通采集和评估不需要语言模型 API 密钥。

数据与输出按基准、策略分开存放：

```text
data/<benchmark>/<policy>/raw/<task>_<camera>_pkl/          # V1 原始数据
data/<benchmark>/<policy>/raw/<task>/<task-config>/data/   # V2 原始数据
data/<benchmark>/<policy>/processed/<task>_<setting>_100.zarr
outputs/<benchmark>/<policy>/<task>/<setting>/demos100/seed0/checkpoints/<epoch>.ckpt
```

其中 `<setting>` 对 V1 为相机型号 `D435`，对 V2 为任务配置。转换器拒绝覆盖已有数据集：先在临时同级目录写入并检查 episode 边界和数组形状，成功后才发布结果；失败可重试，无需删除原始数据。

V1 的观测和动作来自同一记录帧；V2 将时刻 `t` 的观测、状态与 `t+1` 的动作配对。RGB 通道解码保持原实现，不应混用两个版本转换后的数据集。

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

每个尺度接收 **3 帧观测并预测 8 步动作**。数据集提供 7 帧观测窗口和 29 步轨迹，供长、中、短尺度分别选择：

- 观测索引：`[0,3,6]`、`[2,4,6]`、`[4,5,6]`。
- 动作索引：`[7,10,...,28]`、`[7,9,...,21]`、`[7,8,...,14]`。

三个动作块按**长、中、短**顺序拼接。数据集窗口长度不等于单个尺度实际使用的帧数或预测步数。

发布默认值将 DP3 原来的 DDIM/10 改为 DDPM/100，但保留 `sample` 预测目标及 64 维嵌入。论文中的概括设置不能用于覆盖已有 DP3 检查点的网络结构。EMA、warmup、条件输入、损失及裁剪沿用原实现：V1 DP 关闭 EMA，warmup 为 8,000；其余配置启用 EMA，warmup 为 500。当前四条 ALOHA 路线均使用 14 维动作和状态，不支持 16 维检查点。

通过 `--set key=value` 显式覆盖实验参数，例如 `--set training.num_epochs=2`。每次运行保存 `resolved_config.yaml`。使用 `--resume /path/to/epoch.ckpt` 恢复兼容训练；策略配置不一致时会在加载训练状态前拒绝恢复。V1 DP 也保留原有 `latest.ckpt` 自动恢复行为。当前显式指定的输出目录优先于旧机器保存在检查点中的路径，模型、优化器及 epoch/step 计数按原规则恢复。

仅 V1 DP 支持现有多 GPU 训练入口，使用 `--gpus 0,1`。每进程 batch size、梯度累积和调度器步进保留；名义有效 batch size 为 `128 × world_size × gradient_accumulate_every`。其余三条路线使用单 GPU。改变 GPU 数或有效 batch size 会改变实验设置。

V1 DP 已修复两项训练问题：批量采样先填入真实数据，再创建独立张量，避免返回零缓存和覆盖旧批次；分布式损失计算经过 DDP 前向入口，使梯度正常同步。网络参数名、损失计算、优化器设置、编译模式选择和检查点布局保持兼容。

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

加载器按保存的结构创建模型，选择 EMA 或普通权重，恢复归一化器并严格检查参数键。它处理 DDP/编译包装前缀及已知的旧版 V1 ImageNet 常量缓冲区；推理使用 DDPM/100，不重写检查点或改变其预测目标。只加载可信的 pickle 检查点。

熵引导执行（Entropy Guidance，EG）对 100 个**反归一化后的**候选动作块计算跨候选方差，沿用 `torch.var` 的样本修正，再计算 `0.5 * log(2*pi*e*variance + 1e-6)`，对三个尺度、8 步及全部 14 维动作求平均。双臂共享同一个尺度选择：

| 全局熵 | 从第 0 个候选中执行的动作块 |
| --- | --- |
| `H < -6` | 短尺度：索引 `16:24` |
| `-6 <= H < -5.5` | 中尺度：索引 `8:16` |
| `H >= -5.5` | 长尺度：索引 `0:8` |

候选动作不会求平均，选择器也不增加与时间间隔相关的插值。仿真控制、插值和观测更新仍由各基准处理。并行 EG 需要额外显存；结果、调用参数和视频保存在运行目录的 `evaluation/eg_on` 或 `eg_off` 下。评估保留原有有效种子筛选，从 `100000 * (1 + seed)` 开始。

## 短流程试运行

完整训练前，可先使用少量采集数据及独立的数据、输出目录。将上文 `COMMON` 的示范数和任务设置改为实际使用的值，再运行：

```bash
python scripts/hipolicy.py train "${COMMON[@]}" \
  --set training.num_epochs=1 --set training.checkpoint_every=1 \
  --set training.max_train_steps=1 --set training.max_val_steps=1
```

用生成的 `1.ckpt` 执行 `evaluate --eval-episodes 1`，分别关闭和开启 EG，检查视频、解析配置、检查点加载和 episode 完成情况。完整实验应恢复发布默认设置。

CPU 数据读取和分布式梯度检查已通过；完整 Linux GPU 安装、仿真、训练及论文规模复现仍未经验证。

## 常见问题

- **缺少资产或机器人构型 YAML**：下载对应基准资产；V2 资产移动后重新运行路径解析工具。
- **缺少点云**：通过 DP3 路线重新采集 V2 数据，仅 RGB 的原始 episode 无法提供缺失的模态。
- **数据集已存在**：选择新的数据目录，或明确移动旧数据后再转换；转换器不会静默覆盖。
- **检查点键或形状不一致**：确认基准和保存配置，不要用 `strict=False`、修改网络宽度或重新解释 16 维检查点来绕过错误。
- **渲染器、Vulkan 或扩展失败**：先检查 conda 环境、CUDA/Vulkan 驱动及对应扩展源码。
- **显存不足**：检查策略配置和 GPU 容量；调整 batch size 或候选数会改变实验，发布的 EG 路线固定采样 100 个候选。

## 许可证与致谢

本发布保留 [MIT 许可证](release/HiPolicy/LICENSE)。使用的上游代码及完整许可文本如下：

| 上游项目 | 版权方 | 许可文本 |
| --- | --- | --- |
| [RoboTwin V1](https://github.com/RoboTwin-Platform/RoboTwin) | Copyright (c) 2024 Tianxing Chen（陈天行） | [RoboTwin-V1.txt](release/HiPolicy/licenses/RoboTwin-V1.txt) |
| [RoboTwin V2](https://github.com/RoboTwin-Platform/RoboTwin) | Copyright (c) 2025 Tianxing Chen（陈天行） | [RoboTwin-V2.txt](release/HiPolicy/licenses/RoboTwin-V2.txt) |
| [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) | Copyright (c) 2023 Columbia Artificial Intelligence and Robotics Lab | [Diffusion-Policy.txt](release/HiPolicy/licenses/Diffusion-Policy.txt) |
| [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) | Copyright (c) 2024 Yanjie Ze | [3D-Diffusion-Policy.txt](release/HiPolicy/licenses/3D-Diffusion-Policy.txt) |

另外下载的数据集、仿真资产、PyTorch3D 和 cuRobo 保留各自的上游条款和归属。

## 贡献规范

沿用周围 Python 代码风格，保持动态任务类名和检查点参数名，并确保配置键与使用处一致。在对应基准中检查修改，区分 CPU 检查和 GPU 训练，保留上游版权声明及许可文本。

日志默认离线。不要提交凭据、生成的数据、检查点、环境导出、下载资产或生成的绝对路径。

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
