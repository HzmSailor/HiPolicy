# HiPolicy

[English](README.md) | [简体中文](README.zh-CN.md)

**HiPolicy: Hierarchical Multi-frequency Action Chunking for Policy Learning — ECCV 2026**

HiPolicy combines action chunks at multiple temporal frequencies with entropy-guided
execution. This repository provides **DP + HiPolicy** for RGB observations and
**DP3 + HiPolicy** for point clouds on **RoboTwin V1 and V2**.
[Project page](https://hipolicy.github.io/).

The implementation is in [`release/HiPolicy/`](release/HiPolicy/). All commands below
run from that directory unless stated otherwise. Real-robot deployment, datasets,
pretrained checkpoints and the paper PDF are not bundled. Existing trusted
checkpoints can be supplied for evaluation.

[Setup](#environment-setup) · [Training](#collect-convert-and-train) ·
[Evaluation](#evaluation-and-entropy-guidance) · [Short trial run](#short-trial-run) ·
[Licenses](#licenses-and-acknowledgments) · [Citation](#citation)

## Repository layout

```text
README.md / README.zh-CN.md             # English / Chinese documentation
release/HiPolicy/
  policy/diffusion_policy/              # Shared DP package
  policy/diffusion_policy_3d/           # Shared DP3 package
  policy/hipolicy_compat/               # Benchmark-specific datasets and trainers
  benchmarks/robotwin_v1/               # V1 simulation, tasks and data tools
  benchmarks/robotwin_v2/               # V2 simulation, tasks and data tools
  configs/                             # Four active 14D training profiles
  execution/                           # CLI, checkpoint loading and entropy selection
  scripts/                             # CLI, environment and asset helpers
  requirements/                        # Separate benchmark dependency sets
  licenses/                            # Upstream license texts
```

DP retains explicit benchmark branches where the supplied implementations differ,
including ImageNet buffers and loss return values. DP3 shares its network. Run
one benchmark per process and use a separate environment for each benchmark.

## Environment setup

Use Linux, Python 3.8, an NVIDIA GPU, a compatible CUDA 12.1 toolchain, Vulkan and
FFmpeg for simulation. Check `nvidia-smi` and `vulkaninfo` before proceeding.

Use the **corresponding RoboTwin version's official setup instructions** for the
system, simulator and extension prerequisites:

- [RoboTwin V1 official installation](https://github.com/RoboTwin-Platform/RoboTwin/blob/65a6f5bb74794ba193c6bf17d8eae3b74fc2df70/INSTALLATION.md)
  and its [public simplified PyTorch3D source](https://github.com/RoboTwin-Platform/RoboTwin/tree/65a6f5bb74794ba193c6bf17d8eae3b74fc2df70/third_party/pytorch3d_simplified).
- [RoboTwin V2 legacy installation script](https://github.com/RoboTwin-Platform/RoboTwin/blob/8be921a6de6100c11efcabebfd0c88e0d29d6ada/script/_install.sh)
  and [dependency list](https://github.com/RoboTwin-Platform/RoboTwin/blob/8be921a6de6100c11efcabebfd0c88e0d29d6ada/script/requirements.txt).

Keep **HiPolicy's dependency constraints** when following those instructions.
The latest RoboTwin setup has evolved and is not a drop-in environment for this
checkout. In particular, Numba 0.56.4 requires NumPy below 1.24; PyTorch/torchvision,
diffusers, Zarr 2, numcodecs, OpenCV and MoviePy also have compatibility constraints
in the supplied requirements. V1 uses `mplib==0.1.1`; V2 uses `mplib==0.2.1`.

### Install HiPolicy in the selected environment

```bash
git clone https://github.com/HzmSailor/HiPolicy.git
cd HiPolicy/release/HiPolicy
HIPOLICY_ROOT="$PWD"

sudo apt install libvulkan1 mesa-vulkan-drivers vulkan-tools ffmpeg unzip
conda create -n hipolicy-v1 python=3.8
conda activate hipolicy-v1
python -m pip install 'pip>=22,<25'
python -m pip install -r requirements/robotwin_v1.txt
python -m pip install -e .
python scripts/patch_sim_dependencies.py --benchmark robotwin_v1
```

For V2, create and activate `hipolicy-v2`, then use
`requirements/robotwin_v2.txt` and `--benchmark robotwin_v2`. Do not combine the
two benchmark environments. The patch helper backs up dependency files before
applying the corresponding original RoboTwin edits.

### V1: install the official simplified PyTorch3D

After installing the V1 requirements, obtain the extension from the official
RoboTwin V1 source. It installs the Python package `pytorch3d`, which provides
`pytorch3d.ops.sample_farthest_points` used by this release.

```bash
mkdir -p third_party
git clone --branch RoboTwin-1.0 https://github.com/RoboTwin-Platform/RoboTwin.git third_party/robotwin-v1
git -C third_party/robotwin-v1 checkout 65a6f5bb74794ba193c6bf17d8eae3b74fc2df70
python -m pip install -e third_party/robotwin-v1/third_party/pytorch3d_simplified --no-build-isolation
```

This is a publicly available, fixed source revision; the exact revision installed
in the original experiments has not been recovered. V1 RGB collection
and evaluation also use the shared simulator's point-cloud utilities, so this
extension is not only needed by DP3. Training RGB policies from existing processed
data does not require loading the simulator.

### V2: install its point-cloud and planning extensions

The supplied V2 setup used the following upstream references:

```bash
python -m pip install 'git+https://github.com/facebookresearch/pytorch3d.git@stable'
git clone https://github.com/NVlabs/curobo.git benchmarks/robotwin_v2/envs/curobo
python -m pip install -e benchmarks/robotwin_v2/envs/curobo --no-build-isolation
```

The original V2 PyTorch3D/cuRobo commits and complete environment exports are not
available. These commands preserve the supplied setup guidance; they are not a
verified dependency lock. Check resolved revisions and build compatibility against
the corresponding official setup. The complete Linux dependency set and GPU
simulation still require validation.

## Download assets and check rendering

```bash
python scripts/download_assets.py --benchmark robotwin_v1
python scripts/download_assets.py --benchmark robotwin_v2
```

These download the original `ZanxinChen/RoboTwin_asset` and `TianxingChen/RoboTwin2.0`
Hugging Face datasets. V2 resolves embodiment paths after extraction. Use
`--revision DATASET_COMMIT` to pin an asset snapshot. Existing extracted files are
preserved; use a fresh assets directory when intentionally changing revisions.
Downloaded assets and generated absolute-path configurations are ignored by Git.

Run the matching rendering check in each environment:

```bash
python scripts/hipolicy.py render --benchmark robotwin_v1 --policy dp --task block_hammer_beat
python scripts/hipolicy.py render --benchmark robotwin_v2 --policy dp3 --task place_bread_basket
```

## Collect, convert and train

Activate the matching environment and select one row. `--policy` selects both the
observation modality and the corresponding training implementation.

| Route | `BENCHMARK` | `POLICY` | Example `TASK` | Environment |
| --- | --- | --- | --- | --- |
| V1 DP + HiPolicy | `robotwin_v1` | `dp` | `block_hammer_beat` | `hipolicy-v1` |
| V1 DP3 + HiPolicy | `robotwin_v1` | `dp3` | `block_hammer_beat` | `hipolicy-v1` |
| V2 DP + HiPolicy | `robotwin_v2` | `dp` | `place_bread_basket` | `hipolicy-v2` |
| V2 DP3 + HiPolicy | `robotwin_v2` | `dp3` | `place_bread_basket` | `hipolicy-v2` |

The following Bash commands start from `release/HiPolicy/`:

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

After `HIPOLICY_ROOT` is set, these absolute-path invocations work from any directory.
Use `--dry-run` to inspect paths without importing the simulator. Task identifiers
differ between benchmarks. V1 uses per-task YAML and ignores `--task-config`;
V2's `demo_clean` and `demo_randomized` are distinct experiment settings.
`--seed` controls training/evaluation, while collection retains its original
candidate-seed search and saved demonstration seed lists.

The CLI collects **100 demonstrations** by default, overriding V2 YAML's default
of 50. DP consumes `head_cam` RGB and 14D joint state. DP3 enables point-cloud
collection/evaluation, retaining the existing crop, 1,024-point sampling and
XYZ-only policy input. Other modalities enabled in the task YAML are retained.
V2 keeps bundled instruction generation in the workflow to preserve its random
number behavior; ordinary collection/evaluation needs no language-model API key.

### Data and output layout

Paths below are relative to the release root:

```text
data/<benchmark>/<policy>/raw/<task>_<camera>_pkl/          # V1
data/<benchmark>/<policy>/raw/<task>/<task-config>/data/   # V2
data/<benchmark>/<policy>/processed/<task>_<setting>_100.zarr
outputs/<benchmark>/<policy>/<task>/<setting>/demos100/seed0/checkpoints/<epoch>.ckpt
```

`<setting>` means the camera (`D435`) for V1 and task configuration for V2.
Conversion refuses to overwrite an existing dataset. It stages output in a
sibling temporary directory, validates episode boundaries and array shapes, and
publishes only after success. Failed conversions can be retried without deleting
raw data. V1 pairs observations/actions from the same frame; V2 pairs observations
and state at `t` with actions at `t+1`. RGB channel decoding is preserved. Do not
interchange processed datasets between versions.

## Training configuration

| Setting | DP + HiPolicy | DP3 + HiPolicy |
| --- | --- | --- |
| Epochs | 600 | 3,000 |
| Batch per process | 128 | 128 |
| AdamW learning rate | `1e-4` | `1e-4` |
| AdamW betas / weight decay | `[0.9, 0.999]` / `1e-6` | `[0.9, 0.999]` / `1e-6` |
| Scheduler / inference steps | DDPM / 100 | DDPM / 100 |
| Prediction target | `epsilon` | `sample` |
| Diffusion-step embedding | 128 | 64 |
| Action / state dimensions | 14 / 14 | 14 / 14 |

Each scale uses **3 observations and predicts 8 actions**. The dataset exposes a
7-frame observation window and 29-step trajectory. Long/mid/short observations are
sampled at `[0,3,6]`, `[2,4,6]`, `[4,5,6]`; actions at `[7,10,...,28]`,
`[7,9,...,21]`, `[7,8,...,14]`. Predicted chunks are concatenated in **long, mid,
short** order. The dataset window sizes are not the per-scale input/output sizes.

The release changes DP3's supplied DDIM/10 sampler to DDPM/100 while retaining
its `sample` target and 64D timestep embedding for checkpoint compatibility.
The paper's summarized epsilon/128 settings do not override that architecture.
EMA, warmup, conditioning, losses and clipping retain their benchmark-specific
settings: V1 DP keeps EMA off and warmup 8,000; the other profiles keep EMA on
and warmup 500. All four released ALOHA routes use 14D actions and state; 16D
checkpoints are not supported.

Use `--set key=value` for explicit experimental overrides, such as
`--set training.num_epochs=2`. Runs save `resolved_config.yaml`. Resume with
`--resume /path/to/epoch.ckpt`; incompatible policy configurations are rejected
before loading training state. V1 DP also retains automatic `latest.ckpt`
resumption. The selected output root takes precedence over paths saved on another
machine, while optimizer state and epoch/step counters retain their loading rules.

Only V1 DP supports multiple GPUs: use `--gpus 0,1`. Its nominal effective batch
is `128 × world_size × gradient_accumulate_every`. Use one GPU for the other
three routes. Changing GPU count or effective batch defines a new experiment.

V1 DP samples data before creating independently owned batch tensors, preventing
stale zero-filled buffers or changes to previous batches. Its distributed loss
calculation enters DDP's forward path for gradient synchronization. Parameter
names, loss computation, optimizer settings, compilation-mode selection and
checkpoint layout remain compatible.

## Evaluation and entropy guidance

Use a real checkpoint file and the benchmark/policy that produced it:

```bash
CHECKPOINT=/path/to/epoch.ckpt

# Default: sample once and execute the short eight-step chunk.
python "$HIPOLICY_ROOT/scripts/hipolicy.py" evaluate "${COMMON[@]}" \
  --checkpoint "$CHECKPOINT" --eval-episodes 100

# Entropy guidance: sample 100 candidates together in the model batch.
python "$HIPOLICY_ROOT/scripts/hipolicy.py" evaluate "${COMMON[@]}" \
  --checkpoint "$CHECKPOINT" --eval-episodes 100 --entropy-guidance
```

The loader instantiates the saved architecture, selects EMA/model weights,
restores the normalizer and checks state keys strictly. It handles DDP/compile
prefixes and known legacy V1 ImageNet buffers. Inference uses DDPM/100 without
rewriting the checkpoint or changing its prediction target. Load only trusted
pickle-based checkpoints.

Entropy guidance uses 100 **unnormalized** candidate chunks. Variance across
candidates uses the original `torch.var` sample correction. The expression
`0.5 * log(2*pi*e*variance + 1e-6)` is averaged across three scales, eight steps
and 14 action dimensions. Both arms share the selected scale:

| Global entropy | Executed chunk from **candidate 0** |
| --- | --- |
| `H < -6` | Short: `16:24` |
| `-6 <= H < -5.5` | Mid: `8:16` |
| `H >= -5.5` | Long: `0:8` |

Candidates are not averaged. The selector adds no interval-dependent action
interpolation; simulator control and observation updates remain benchmark-specific.
Parallel sampling preserves the original V2 batch-expansion convention and
attention layout, and requires additional GPU memory. Results, invocation
arguments and videos are saved under `evaluation/eg_on` or `evaluation/eg_off`
inside the run directory. Valid-seed filtering is retained; evaluation starts
from `100000 * (1 + seed)`.

## Short trial run

Before a full run, use a small collected dataset and separate data/output roots.
Set `COMMON` to the actual demonstration count and matching task setting, then run:

```bash
python scripts/hipolicy.py train "${COMMON[@]}" \
  --set training.num_epochs=1 --set training.checkpoint_every=1 \
  --set training.max_train_steps=1 --set training.max_val_steps=1
```

Evaluate the generated `1.ckpt` with `--eval-episodes 1`, with and without
`--entropy-guidance`. Check videos, resolved configuration, checkpoint loading
and episode completion. Restore published settings for full experiments.

CPU data-loading and distributed-gradient checks have passed. Full Linux GPU
installation, simulation, training and paper-scale reproduction remain unverified.

## Troubleshooting

- **Missing assets or embodiment YAML:** download matching assets; rerun V2's path
  resolver after moving them.
- **Missing point clouds:** recollect via the DP3 route; RGB-only raw episodes cannot
  provide that modality.
- **Dataset already exists:** choose another data root or move the previous store
  deliberately. Conversion does not silently replace data.
- **Checkpoint key/shape mismatch:** verify benchmark and saved configuration. Do
  not bypass strict loading, change widths or reinterpret 16D checkpoints.
- **Renderer/Vulkan or extension error:** verify the active environment, CUDA/Vulkan
  drivers and the corresponding official extension build instructions.
- **Out of GPU memory:** check the selected profile and GPU capacity. Changing batch
  size or candidate count changes the experiment; released entropy guidance uses
  100 candidates.

## Licenses and acknowledgments

This release includes source from RoboTwin V1/V2, Diffusion Policy and 3D Diffusion
Policy. The existing [MIT LICENSE](release/HiPolicy/LICENSE) and complete upstream
license texts are retained:

| Source | Copyright holder | License text |
| --- | --- | --- |
| [RoboTwin V1](https://github.com/RoboTwin-Platform/RoboTwin) | Copyright (c) 2024 Tianxing Chen (陈天行) | [RoboTwin-V1.txt](release/HiPolicy/licenses/RoboTwin-V1.txt) |
| [RoboTwin V2](https://github.com/RoboTwin-Platform/RoboTwin) | Copyright (c) 2025 Tianxing Chen (陈天行) | [RoboTwin-V2.txt](release/HiPolicy/licenses/RoboTwin-V2.txt) |
| [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) | Copyright (c) 2023 Columbia Artificial Intelligence and Robotics Lab | [Diffusion-Policy.txt](release/HiPolicy/licenses/Diffusion-Policy.txt) |
| [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) | Copyright (c) 2024 Yanjie Ze | [3D-Diffusion-Policy.txt](release/HiPolicy/licenses/3D-Diffusion-Policy.txt) |

External datasets, assets, PyTorch3D and cuRobo are downloaded separately and retain
their own terms and attribution.

## Contributing

Follow nearby Python style, preserve dynamic task names and checkpoint parameter
names, and keep configuration keys consistent with their consumers. Check changes
in the relevant benchmark and distinguish CPU checks from GPU training. Retain
upstream copyright and license texts.

Logs default to offline mode. Do not commit credentials, generated data, checkpoints,
local environment exports, downloaded assets or generated absolute paths.

## Citation

If you use HiPolicy, please cite the official ECCV 2026 publication:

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

[Official ECCV 2026 publication](https://link.springer.com/chapter/10.1007/978-3-032-37447-9_20)
