# Repository Guidelines

## Project Structure & Module Organization

The open-source implementation lives in `release/HiPolicy/`. Run installation,
training, and validation commands from that directory unless stated otherwise.
The historical top-level `RoboTwin-V1/` and `RoboTwin-V2/` trees were removed;
commit `28c0f8a` retains them for optional source-parity comparisons.

- `policy/diffusion_policy/` and `policy/diffusion_policy_3d/`: shared DP and DP3.
- `policy/hipolicy_compat/`: benchmark-specific datasets and training loops.
- `benchmarks/robotwin_v1/` and `benchmarks/robotwin_v2/`: simulation environments,
  tasks, collection, conversion, and benchmark configuration.
- `configs/`: active training profiles and historical reference configurations.
- `execution/`: CLI, paths, checkpoints, and entropy-guided execution.
- `scripts/`, `tests/`, and `docs/`: setup helpers, CPU checks, and validation records.
- `licenses/` and `NOTICE.md`: upstream license texts and attribution.

## Build, Test, and Development Commands

Follow `release/HiPolicy/README.md`. Use separate environments for RoboTwin V1
and V2 because their simulator dependencies differ. Simulation requires Linux,
compatible NVIDIA GPUs and drivers, and separately downloaded assets.

From `release/HiPolicy/`:

- Install the selected `requirements/robotwin_v1.txt` or `robotwin_v2.txt`, then
  run `python -m pip install -e .`.
- Run `python scripts/hipolicy.py --help` for collection, conversion, training,
  evaluation, and rendering options; use `--dry-run` to inspect resolved paths.
- Run `python -m unittest discover -s tests -p 'test_*.py' -v` in the installed
  policy environment, and `python scripts/check_computation.py` for source-body
  fingerprint checks.
- For optional original/release comparisons, supply a separate historical
  source snapshot with `--original-root`; see `docs/VALIDATION.md`.

## Coding Style & Naming Conventions

Use four-space Python indentation, `snake_case`, and the surrounding style.
Preserve dynamically loaded task class names, checkpoint parameter names, and
benchmark-specific behavior unless the task explicitly authorizes changing them.
Keep YAML keys consistent with their consumers. Prefer CLI/configuration values
and paths relative to the release root over machine-specific paths.

## Testing Guidelines

Run checks appropriate to the changed behavior. Distinguish syntax/configuration
checks and CPU experiments from GPU simulation, real-data training, and paper
reproduction. Report missing dependencies and hardware limitations accurately.
For policy changes, record benchmark, policy, task, seed, configuration, and
checkpoint. Preserve original source manifests as historical provenance records.

## Commit & Pull Request Guidelines

Use concise imperative subjects describing the final change. PRs should explain
behavior changes and relevant validation. Preserve unrelated local edits. Keep
generated datasets, checkpoints, credentials, and machine-specific paths out of
commits, and retain upstream copyright notices and license texts.
