# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

RLMind: a personal rework of GigaLearnCPP, a Rocket League PPO training framework. The environment/simulation is C++ (RocketSim v3, written in Rust, bridged to C++), exposed to Python via nanobind as the `sim` module; the learning loop (PPO, distillation, opponent pools) is Python/PyTorch. Windows x64 only (uses `msvcrt`, MSVC, `.bat` scripts).

## Requirements

Python 3.11, VS2022 C++ build tools, Rust 1.95+, CMake + Ninja, and (for GPU training) an NVIDIA GPU; Python packages are in `requirements.txt`. `collision_meshes` come from RLArenaCollisionDumper.

## Build

The Rust RocketSim (`RocketSim/`, with the C bridge in `sim/rocketsim/bridge.rs`) is built by cargo into `rsbridge.lib`, which CMake links into the `_sim` nanobind module (`sim/_sim*.pyd`, output straight into `sim/`). `RLMind.exe` is a tiny launcher that embeds Python and runs `main.py`.

```powershell
cmake --preset x64-RelWithDebInfo                  # configure (Ninja + cl.exe; run from a VS2022 x64 dev shell)
cmake --build out/build/x64-RelWithDebInfo         # builds rsbridge, _sim, RLMind.exe
tests\build_sim.bat                                # rebuild only _sim (calls vcvars64 itself; run from repo root)
```

`_sim` must be rebuilt after any change to `sim/**/*.cpp|h` or the Rust sources; a running training process keeps the old `.pyd` loaded. `collision_meshes/` (gitignored) must be present at the repo root.

## Run

```powershell
python main.py        # training: edit makeEnv() and the LearnerConfig values in main.py directly
```

`main.py` is the config file: rewards, terminals, obs builder, action parser, mutators, and all hyperparameters live there. There is no CLI or config file. Checkpoints go to `cfg.checkpointFolder` (`checkpoints/`, gitignored; the paths in `main.py` like `out/build/x64-RelWithDebInfo/...` are relative to the repo root). `cfg.renderMode = True` plays the newest save into RocketSimVis (`RocketSim/rocketsim-vis`, UDP port 9273) instead of training.

Two reward-viz scripts live at the repo root rather than in `tests/`: `test_reward_viz.py` checks that `getRewardViz()` values sum to the aggregated rewards; `test_reward_viz_gui.py` sends render/reward packets to a running RocketSimVis (start it first). Both are headed "run with the Python313 exe".

## TimeToPos benchmark

`bench/ttp_bench.cpp` scores `sim/rewards/TimeToPos.h` against real RocketSim rollouts and against the frozen baseline `bench/legacy/TimeToPos_v0.h`, and times both. Build with `benchuild_ttp_bench.bat` (needs the prebuilt `rsbridge.lib`), run `out	tp_bench.exe [GOAHER]` (suites), `TTP_SEED=n` for a different scenario set. Results of the last run are in `bench/results/`.

## Tests

There is no pytest/unittest harness and no lint config.

- Python tests in `tests/test_*.py` are standalone scripts that count their own pass/fail and need the built `_sim`: `python tests/test_gae.py`. Run a single test by running its file. `test_pfsp*.py` / `test_external_opponents.py` use `tests/fakes.py` (fake EnvSet/PPO, no GPU or env stepping).
- C++ probes/benchmarks in `tests/*.cpp` are built by matching `tests/build_<name>.bat` (each compiles directly with `cl` against the prebuilt `out/build/x64-RelWithDebInfo/cargo/release/rsbridge.lib`, so build the project first) and produce `out/<name>.exe`.
- Rust equivalence tests: `cargo test --manifest-path sim/rocketsim/Cargo.toml`.

## Architecture

**C++ side (`sim/`, namespace `RLGC`)** — the GGL-style env framework:
- `EnvSet` owns many `Arena`s (one per game, stepped in parallel by `util/ThreadPool`) and a batched `GameState` that is shared with Python as zero-copy numpy views (`Bind.cpp`: `View`/`ToArray` helpers, `GetStats` for per-player/per-game metrics). `GAE.cpp` computes advantages/returns in C++.
- Pluggable per-env components, each in its own dir and bound in `Bind.cpp`: `obs/` (ObsBuilder), `actions/` (ActionParser; `LookupTableAction` is the discrete action set), `rewards/`, `terminals/`, `mutators/` (state setters). **Adding a new component means defining it in its header and registering it in `Bind.cpp`**, then rebuilding `_sim`.
- `sim/rocketsim/*.cpp|h` is the C++ wrapper over the Rust sim's C ABI (`bridge.rs`); `rewards/TimeToPos.h` is the analytic time-to-position estimator behind `PossessionReward` (see `docs/possession_timetopos_improvements.md` for its validation history and known limits).
- `sim/__init__.py` re-exports `_sim` and defines the plain-Python `Env` object that `makeEnv()` returns (rewards as `(reward, weight)` pairs, terminals, obs builder, etc.); `PyEnvSet` in `Bind.cpp` keeps these Python objects alive.

**Python side (`learn/`)**:
- `learner.py` — `Learner`/`LearnerConfig`: the main loop (collect via `EnvSet` → GAE → PPO update), checkpointing, wandb metrics, optional overlapped collect/learn thread, render mode. `stepCallback` in `main.py` adds custom metrics from `envSet.getStats()`.
- `ppo.py` — shared-head/policy/critic MLP (or attention) models, CUDA-graph inference, mixed precision. `entropy.py` / `kl.py` are adaptive controllers for entropy scale and KL-targeted LR; `rewardschedule.py` ramps reward weights over steps.
- `versions.py` / `opponents.py` — saved policy versions, Elo skill tracker, past-opponent games (orange side plays an old version), PFSP sampling, and external opponents loaded from other runs' `models.pt` (possibly other architectures/team sizes via obs adapters).
- `distill.py` — transfer learning: a frozen teacher model (path in `cfg.transferFrom`, may be a different team size via `makeObsAdapter`) pre-trains the fresh student by distillation, then an optional KL "teacher pull" term is added during PPO. Ignored when resuming a checkpoint.

**`rlbot/`** — standalone RLBot v4 bot that loads a checkpoint's `models.pt` (copied into `rlbot/model/`) and mirrors the training obs/action code in Python (`obs.py`, `lookup_table_action.py`). Changes to obs builders or the lookup action table in C++ must be mirrored here.

## Conventions

- Python files mix 4-space and tab indentation (e.g. top of `learner.py`); match the surrounding code when editing.
- `.zcode/` holds another tool's plans/backups; not part of the project.
