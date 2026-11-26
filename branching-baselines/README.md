# Branching Baselines

Isolated integration workspace for evaluating **T-BranT, TreeGate, and Mamba-branching** against the current TGPPO evaluation protocol. The project owns its adapters, configuration, run records, and reports. It references the existing solver sources, models, data, and Conda environments by absolute path; it does not edit or duplicate those frozen assets.

## Current phase

Code integration and interface preflight only. No baseline training, expert-data collection, or full benchmark has been started. The three bounded callback smoke checks passed; all used random weights except Mamba, which loaded the frozen existing checkpoint. See [the preflight record](docs/CODE_INTEGRATION_AND_PREFLIGHT.md).

## Layout

```text
configs/       target protocol and source locations
src/           shared observation contract and method adapters
scripts/       read-only asset audit and bounded preflight tools
docs/          integration decisions, blockers, and phase reports
runs/          future logs/results; currently empty
```

## Referenced assets

- Current evaluation protocol and 25/66 MIPLIB instances: `research/tgppo/experiments/paper-trainmode-20261108/` and `research/tgppo/datasets/`.
- SCIP 6.0.1 plus the tested custom PySCIPOpt binding: `research/tgppo/solver/` and `research/tgppo/experiments/stage4/metrics_binding/`.
- T-BranT/TreeGate source: `research/tgppo/setup/TBranT/`.
- Mamba-branching source, MILP-S checkpoint and its independent environment: `research/mamba-branching/`.

The model and runtime paths in [asset_paths.json](configs/asset_paths.json) are references, not copied files. Future baseline runs must snapshot source hashes and environment identities into this project's `runs/` tree.

## Safety boundary

Scripts under `scripts/` are limited to asset checks, model-shape checks, and explicitly bounded interface smoke runs. The project has no training or full-evaluation launcher yet. The unified preflight entry point is:

```bash
bash research/branching-baselines/scripts/run_preflight.sh --nodes 12 --seconds 20
```

A future training/evaluation launcher will be added only after model provenance, training-data coverage, root-policy behavior, and the solver protocol are frozen and accepted.
