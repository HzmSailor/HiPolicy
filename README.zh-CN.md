# HiPolicy

[English](README.md) | 简体中文

**HiPolicy: Hierarchical Multi-frequency Action Chunking for Policy Learning — ECCV 2026**

本仓库提供 HiPolicy 的仿真实现，支持 RoboTwin V1、V2 上的 **DP + HiPolicy**（RGB 观测）和 **DP3 + HiPolicy**（点云观测）。[项目主页](https://hipolicy.github.io/)

开源代码位于 [`release/HiPolicy/`](release/HiPolicy/)。实现保留原始网络结构、时间采样、归一化及检查点参数名，并修复了 V1 DP 的批量数据读取和分布式梯度同步。真实机器人部署、数据集、预训练检查点及论文 PDF 不随仓库发布；评估时可提供已有的可信检查点。

[安装](#环境安装) · [训练](#数据采集转换与训练) · [评估](#检查点评估与熵引导执行) · [验证](#验证与复现) · [许可证](#许可证与致谢) · [Citation](#citation)

## 目录结构

以下路径均相对于 `release/HiPolicy/`：

```text
policy/diffusion_policy/       # DP 共享实现，保留原始导入路径
policy/diffusion_policy_3d/    # DP3 共享实现，保留原始导入路径
policy/hipolicy_compat/        # V1/V2 数据集与训练器兼容实现
benchmarks/robotwin_v1/        # V1 仿真、任务、采集与转换
benchmarks/robotwin_v2/        # V2 仿真、任务、语言描述与资产配置
configs/                      # 四条 14 维训练路线及历史参考配置
execution/                    # 命令行、检查点加载与熵引导执行
scripts/                      # 环境、资产与验证工具
requirements/                 # 两个基准各自的依赖列表
tests/                        # CPU 回归测试及合成数据
docs/                         # 来源、计算指纹与验证结果的 JSON 记录
licenses/                     # 上游项目的完整许可证文本
```

DP 对两个基准原本不同的计算保留显式分支，包括 ImageNet 常量缓冲区及损失返回值；DP3 共享同一网络实现。每个进程只运行一个基准，并为 V1、V2 分别建立环境。

## 环境安装

### 基础环境与版本选择

仿真使用 Linux、Python 3.8、NVIDIA GPU、兼容的 CUDA 12.1 工具链、Vulkan 和 FFmpeg。先确认 `nvidia-smi`、`vulkaninfo` 正常工作，驱动支持 SAPIEN 光线追踪。CPU 测试不需要 SAPIEN 或仿真资产。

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

使用 [RoboTwin V1 官方提供的精简 PyTorch3D](https://github.com/RoboTwin-Platform/RoboTwin/tree/65a6f5bb74794ba193c6bf17d8eae3b74fc2df70/third_party/pytorch3d_simplified)。以下命令固定其公开源码版本；相对软链接也让环境记录工具能够找到该扩展：

```bash
mkdir -p third_party
git clone --branch RoboTwin-1.0 https://github.com/RoboTwin-Platform/RoboTwin.git third_party/robotwin-v1
git -C third_party/robotwin-v1 checkout 65a6f5bb74794ba193c6bf17d8eae3b74fc2df70
ln -s robotwin-v1/third_party/pytorch3d_simplified third_party/pytorch3d_simplified
python -m pip install -e third_party/pytorch3d_simplified --no-build-isolation
```

`pytorch3d_simplified` 是源码目录名，安装后的导入名仍为 `pytorch3d`。V1 共享仿真环境会导入并使用点云最远点采样，因此 RGB 采集和评估也需要这个扩展。上述公开版本提供了明确的安装来源，但现有记录尚不能证明它与原论文实验安装的版本完全相同。

### RoboTwin V2

另建并激活 Python 3.8 环境 `hipolicy-v2`，使用 `requirements/robotwin_v2.txt` 安装策略依赖，并将补丁命令中的基准换为 `--benchmark robotwin_v2`。然后安装 V2 的点云与规划扩展：

```bash
python -m pip install 'git+https://github.com/facebookresearch/pytorch3d.git@stable'
git clone https://github.com/NVlabs/curobo.git benchmarks/robotwin_v2/envs/curobo
python -m pip install -e benchmarks/robotwin_v2/envs/curobo --no-build-isolation
```

V1 使用 `mplib==0.1.1`，V2 使用 `mplib==0.2.1`，不能混装在同一环境中。补丁工具会先备份依赖文件，再应用原 RoboTwin 安装方案中的修改。

V2 上述 PyTorch3D/cuRobo 命令沿用原有安装指导，并非已验证的依赖锁；原实验的精确提交版本和完整环境导出仍缺失。固定并记录实际使用的版本，不要把可变的 `stable` 或默认分支当作论文环境的精确记录。

```bash
python scripts/record_environment.py --output outputs/environment.json
```

本发布尚未完成 Linux GPU 的完整安装、仿真和论文规模复现；下文区分已完成的 CPU 验证与仍需执行的 GPU 检查。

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

发布默认值将 DP3 原来的 DDIM/10 改为 DDPM/100，但保留 `sample` 预测目标及 64 维嵌入。论文中的概括设置不能用于覆盖已有 DP3 检查点的网络结构。EMA、warmup、条件输入、损失及裁剪沿用原实现：V1 DP 关闭 EMA，warmup 为 8,000；其余配置启用 EMA，warmup 为 500。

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

## 验证与复现

### 已完成的 CPU 检查

在已安装策略依赖的环境中，从发布目录运行：

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python -m unittest discover -s tests -p 'test_v1_*.py' -v
python scripts/check_computation.py
```

完整 CPU 测试套件的 **20 项测试已通过**，覆盖配置组合、任意工作目录调用、四条数据转换路线、观测/动作对齐、失败重试和禁止覆盖、熵阈值、首候选执行、单样本及 100 候选批量接口、严格检查点加载与跨目录恢复。合成检查点采用紧凑模型，不是论文训练权重。

V1 DP 新增回归测试使用真实数据集类和临时 Zarr：检查非零 RGB/状态/动作、128 条及较小批次、episode 边界补帧、批次独立存储，以及 1/2 个 worker 的预取。双进程 Gloo 测试检查普通训练、梯度累积、编译包装和缩放梯度，与合并全局批次的参考计算比较；两进程参数一致，并验证旧 DDP 检查点键和严格加载。上面的第二条命令可单独运行这部分回归。

原发布整理还完成了四条路线的完整网络结构对照，以及固定输入下的 CPU 数值对照：动作、损失、梯度哈希和一次 AdamW 更新后的状态哈希完全一致（`rtol=0`、`atol=0`）。这些检查使用原始调度器/优化器、batch size 2、合成观测与动作、恒等归一化器及固定随机种子，不验证训练后任务表现、新默认采样器或完整模型的 100 候选 EG。大型结构比较使用 meta device，RGB 形状检查使用 CPU 编码器；对照脚本通过独立子进程防止误导入同一套代码。

[`computation_manifest.json`](release/HiPolicy/docs/computation_manifest.json) 检查 64 个可执行函数体：63 个保留原指纹，V1 DP 训练循环同时记录原始哈希、修复后哈希和原因。检查点路径相关代码另作排除；这些指纹不声称修复后的训练器应重现旧错误行为。[`source_manifest.json`](release/HiPolicy/docs/source_manifest.json) 保留历史文件来源和哈希，[`validation_summary.json`](release/HiPolicy/docs/validation_summary.json) 记录四条路线的 CPU 对照结果。

本地验证使用 macOS、Python 3.9 和 PyTorch/torchvision `2.4.1/0.19.1`。原始数值对照使用 NumPy `1.23.5`，近期训练回归使用 NumPy `1.26.4`；本地可用的 numba `0.60.0`、numcodecs `0.12.1` wheel 不替代发布的 Linux 依赖。CUDA 固定内存传输、CUDA AMP/NCCL 和完整 HiPolicy 训练仍需 Linux GPU 验证。损失转发适配器使用已固定 PyTorch `2.4.1` 的 `_run_ddp_forward` 钩子；升级 PyTorch 时应重新检查该钩子并运行分布式回归。

### 原始实现对照

原顶层源码目录已从当前版本删除，提交 `28c0f8a` 保留了 `RoboTwin-V1/`、`RoboTwin-V2/`。从发布根目录将这两个目录提取到独立位置：

```bash
mkdir -p outputs/original-source
git -C ../.. archive 28c0f8a RoboTwin-V1 RoboTwin-V2 | tar -x -C outputs/original-source
ORIGINAL_ROOT="$PWD/outputs/original-source"
```

`ORIGINAL_ROOT` 必须同时包含 `RoboTwin-V1/`、`RoboTwin-V2/`。在匹配的基准环境中运行：

```bash
python scripts/verify_parity.py --original-root "$ORIGINAL_ROOT" \
  --benchmark robotwin_v1 --policy dp --mode numerical --device cpu \
  --output outputs/parity/cpu-v1-dp

bash scripts/verify_gpu.sh "$ORIGINAL_ROOT" robotwin_v1 dp  outputs/parity/v1-dp
bash scripts/verify_gpu.sh "$ORIGINAL_ROOT" robotwin_v1 dp3 outputs/parity/v1-dp3
bash scripts/verify_gpu.sh "$ORIGINAL_ROOT" robotwin_v2 dp  outputs/parity/v2-dp
bash scripts/verify_gpu.sh "$ORIGINAL_ROOT" robotwin_v2 dp3 outputs/parity/v2-dp3

python scripts/check_checkpoint.py --benchmark "$BENCHMARK" --checkpoint "$CHECKPOINT"
```

CPU 对照可按其余三个基准/策略组合分别运行。完整 DP3 模型及 AdamW 状态需要数 GB 内存，已有本地对照使用 16 GiB Mac。数值差异会使检查失败，应先分析差异，再决定是否需要容差。此对照区分打包前后的模型计算一致性与新的默认训练/EG 设置，不能代替真实数据训练和多 GPU 验证。

使用对应的基准和检查点文件，对其余组合重复 CPU 与检查点检查。在 CPU 上检查检查点时添加 `--device cpu`，默认设备为 `cuda:0`。检查点检查验证保存的结构、归一化器和 EG 开关的合成推理，不测量机器人操作成功率。

### Linux GPU 冒烟测试与完整复现

为四条路线分别使用独立的测试数据/输出目录，渲染、采集并转换少量示范。将上文 `COMMON` 的路径和示范数改为此次测试实际使用的值，再运行：

```bash
python scripts/hipolicy.py train "${COMMON[@]}" \
  --set training.num_epochs=1 --set training.checkpoint_every=1 \
  --set training.max_train_steps=1 --set training.max_val_steps=1
```

用生成的 `1.ckpt` 执行 `evaluate --eval-episodes 1`，分别关闭和开启 EG，检查视频、解析配置、检查点加载和 episode 完成情况。论文规模实验应恢复发布默认值，运行目标任务矩阵，使用 100 条示范和 100 次评估，并记录任务设置、种子、检查点、EG 模式、成功次数、配置、环境、资产版本与 GPU。

仍待完成或取得：原实验完整环境和扩展版本记录、作者训练检查点、真实原始/转换数据对照、Linux 安装与 CUDA 数值对照、仿真采集/训练/评估冒烟测试及论文规模复现。CPU 测试和语法检查不能证明任务成功率；本发布不据此声明复现了论文结果。

## 常见问题

- **缺少资产或机器人构型 YAML**：下载对应基准资产；V2 资产移动后重新运行路径解析工具。
- **缺少点云**：通过 DP3 路线重新采集 V2 数据，仅 RGB 的原始 episode 无法提供缺失的模态。
- **数据集已存在**：选择新的数据目录，或明确移动旧数据后再转换；转换器不会静默覆盖。
- **检查点键或形状不一致**：确认基准和保存配置，不要用 `strict=False`、修改网络宽度或重新解释 16 维检查点来绕过错误。
- **渲染器、Vulkan 或扩展失败**：先检查 conda 环境、CUDA/Vulkan 驱动及对应扩展源码。
- **显存不足**：检查策略配置和 GPU 容量；调整 batch size 或候选数会改变实验，发布的 EG 路线固定采样 100 个候选。

## 发布来源与历史配置

本发布将 DP/DP3 按基准差异整理为共享策略和兼容训练器，提供不依赖当前工作目录的 CLI、显式检查点路径、独立的数据/输出目录、离线日志、配置记录、资产下载和依赖补丁。机器专用路径、未使用的模型备份和额外策略代码已移除，运行所需的仿真任务及语言工具保留。

转换器保留原数值、通道顺序及时间对齐，增加临时写入、完整性检查和失败清理；V2 DP3 的 Zarr chunk 形状已修正。恢复训练时保留当前输出路径，不恢复旧机器的路径。计算指纹工具兼容 Python 3.8 的 AST 表示。网络编码器、U-Net、注意力、归一化和损失仍保留原计算；训练默认值、EG 入口以及上文 V1 DP 数据/同步修复是明确记录的变更。

[`configs/reference/`](release/HiPolicy/configs/reference/) 中的 `robot_dp_16.yaml` 及其任务定义仅作历史参考，不由公开 CLI 加载。当前 ALOHA 路线使用 14 维动作；历史 16 维配置匹配的代码和检查点来源未知，本发布没有为使其运行而修改网络或时间采样。

## 许可证与致谢

本发布保留 [MIT 许可证](release/HiPolicy/LICENSE)。使用的上游代码及完整许可文本如下：

| 上游项目 | 版权方 | 许可文本 |
| --- | --- | --- |
| [RoboTwin V1](https://github.com/RoboTwin-Platform/RoboTwin) | Copyright (c) 2024 Tianxing Chen（陈天行） | [RoboTwin-V1.txt](release/HiPolicy/licenses/RoboTwin-V1.txt) |
| [RoboTwin V2](https://github.com/RoboTwin-Platform/RoboTwin) | Copyright (c) 2025 Tianxing Chen（陈天行） | [RoboTwin-V2.txt](release/HiPolicy/licenses/RoboTwin-V2.txt) |
| [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) | Copyright (c) 2023 Columbia Artificial Intelligence and Robotics Lab | [Diffusion-Policy.txt](release/HiPolicy/licenses/Diffusion-Policy.txt) |
| [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) | Copyright (c) 2024 Yanjie Ze | [3D-Diffusion-Policy.txt](release/HiPolicy/licenses/3D-Diffusion-Policy.txt) |

另外下载的数据集、仿真资产、PyTorch3D 和 cuRobo 保留各自的上游条款和归属。来源清单记录所保留代码的来源；发布目录不包含上游 Git 历史或私人实验产物。

## 贡献规范

使用四空格缩进、`snake_case` 和周围代码的风格。保持动态加载的任务类名、检查点参数名、YAML 与消费者之间的对应关系；未经明确设计变更，不应统一掉基准原有的行为差异。路径优先使用 CLI、配置或发布根目录的相对路径。

针对实际变更运行检查，明确区分语法/CPU 测试、GPU 仿真和论文复现。策略变更应记录基准、策略、任务、种子、配置和检查点。提交标题简洁说明变更，PR 解释行为和验证结果，并保留无关本地修改及上游版权声明。

日志默认离线。不要提交凭据、数据集、环境导出、权重、下载资产、日志或生成的绝对路径。历史来源清单保留为可追溯记录。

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
