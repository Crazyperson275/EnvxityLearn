# RLMind

RLMind is sort of my personal take on [GigaLearnCPP](https://github.com/ZealanL/GigaLearnCPP-Leak), just prioritising and fixing parts that were unfinished before the leak, along with a few changes of my own.

I liked GigaLearnCPP to a certain extent, but I thought it'd be nice to take it upon myself & modify the framework without losing what made it good in the first place. This goes beyond simple bug fixes and restructures quite a bit of the project while preserving lots of the original files.

The biggest change is moving from [RocketSim 2.2.1](https://github.com/ZealanL/RocketSim/releases/tag/v2.2.1) to [RocketSim v3-rust](https://github.com/ZealanL/RocketSim/tree/v3-rust).

## So what's different?

- This uses RocketSim v3-rust instead of 2.2.1
- Quite a fair few commonly known bug fixes
- [nanobind](https://github.com/wjakob/nanobind) instead of pybind11 for the Python/C++ bindings
- A much simpler project layout; Python for scripts/configs, and C++ for the *s p e e d !*
- CUDA graphs for policy inference
- A new RLBot implementation for loading trained checkpoints and playing through **RLBot v4** (not v5; I'm not the biggest fan here).

## Requirements

On your own computer RLMind is only built for 64-bit Windows (it can also train on [Modal](#training-on-modal)), so you'll need:

- Python 3.11 or newer
- VS2022 w/ C++ build tools
- Rust 1.95+
- CMake & Ninja
- An NVIDIA GPU for CUDA training (CPU also works, just a lot slower)

The Python packages are in `requirements.txt`. Its pins suit Python 3.11/3.12 (`numpy==1.26.4` has no 3.13 builds); 3.13 works with newer numpy and torch. `_sim` only loads in the Python version it was built with, so install the packages into the interpreter CMake finds (it prints `Found Python: ...` while configuring) and run everything with that one. If `python` on your PATH is a different version, use e.g. `py -3.13` instead.

You'll also need Rocket League's `collision_meshes` in a folder of that name at the project root, which you can get using [RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper).

## Build

```powershell
.\build.bat
```

It finds Visual Studio, configures the `x64-RelWithDebInfo` preset on the first run and builds the Rust simulator, the `sim/_sim*.pyd` Python module and `out/build/x64-RelWithDebInfo/RLMind.exe`. Rebuild after any change to the C++ or Rust sources, with training stopped (a running process keeps `_sim` loaded).

For a faster `_sim`, run this instead (with training stopped):

```powershell
.uild_pgo.bat
```

It builds an instrumented module, runs `bench/pgo_workload.py` (the games from `makeEnv()` with random actions) and relinks with the recorded profile (MSVC PGO, C++ only). Results are bit-identical to `build.bat`'s. The next `build.bat` that relinks goes back to a normal build, so run it again after changing the C++, and after changing `makeEnv()`: code the profile never saw can end up slightly slower.

## Run

`main.py` is the config file: edit `makeEnv()` (rewards, terminals, obs, actions, mutators) and the `configure*` functions (hyperparameters and features), then train with either:

```powershell
python main.py
```

or `RLMind.exe`, a small launcher that runs the same `main.py` with the Python it was built against.

- **Checkpoints** go to `cfg.checkpointFolder` (default `checkpoints`), relative to the working directory: `checkpoints/` with `python main.py` from the project root, `out/build/x64-RelWithDebInfo/checkpoints/` with `RLMind.exe`. The two don't see each other's saves.
- **Keys**, in the training console: `Q` saves and quits after the current iteration, `B` makes a [backup](#backups).
- **Render mode:** start [RocketSimVis](RocketSim/rocketsim-vis) (UDP port 9273), set `cfg.renderMode = True` in `main.py` and run it to watch the newest save instead of training.
- **Metrics** go to wandb (`wandb login` once), or set `cfg.sendMetrics = False`.

## Layout

| Path | What's in it |
| --- | --- |
| `main.py` | The training config |
| `learn/` | The Python learning side: the `Learner` loop, PPO and models, opponents and versions, distillation, exploiters, metrics, backups |
| `sim/` | The C++ game side, exposed to Python as `sim`: `rewards/`, `obs/`, `actions/`, `terminals/`, `mutators/`, bindings in `bind/`, the RocketSim bridge in `rocketsim/` |
| `RocketSim/` | RocketSim v3 (Rust) and RocketSimVis |
| `rlbot/` | [RLBot v4 bot](rlbot/README.md) for playing a checkpoint |
| `bench/` | Checks and benchmarks |
| `docs/` | Design notes and past measurements |
| `modal_app.py`, `modal_config.py` | Training on Modal |
| `vast_app.py`, `vast_config.py` | Training on Vast.ai |

## Adding a reward or obs builder

1. Write the class in a header under `sim/rewards/` (subclass `Reward`, override `GetReward`; `CommonRewards.h` includes the reward headers) or `sim/obs/` (subclass `ObsBuilder`, override `BuildObs`, and give `GetVersion` a `name:version` string; bump it when the layout changes). If it reads `GameState::ballPred`, return the ticks from `GetBallPredTicks()` and call `UpdatePredFromArena()` before reading.
2. Register it in `sim/bind/Components.cpp` (include the header and bind the class).
3. Run `build.bat`.
4. Use it in `makeEnv()` as `sim.YourClass(...)`; rewards are `(reward, weight)` pairs.

`rlbot/` has its own Python copy of `AdvancedObs` and the action table, so mirror changes to those there.

## Checks

There's no test framework. From the project root, with the same Python:

```powershell
python bench/run_checks.py
```

runs the Python checks in `bench/` and prints pass/fail (GPU ones are skipped without CUDA; `--consume` adds the slow `consume_equiv.py`). Not included:

| Check | How to run |
| --- | --- |
| Rust simulator tests | `cargo test --manifest-path sim/rocketsim/Cargo.toml` |
| `AerialDistanceReward` unit tests | `bench\build_aerial_test.bat`, then `out\aerial_distance_test.exe` (currently 39/52: expectations predate the reward) |
| TimeToPos accuracy/speed benchmark | `bench\build_ttp_bench.bat`, then `out\ttp_bench.exe GOAXER` |
| Golden-master check of the C++ side | `bench/golden_equiv.py --save` / `--compare`, see its header |
| Reward viz in RocketSimVis | start RocketSimVis, then `python bench/reward_viz_gui.py` |
| Aerial tests replayed in RocketSimVis | `python bench/aerial_test_viz.py --launch` (after building them) |

Build the two C++ benchmarks from the project root, after `build.bat`.

## Training on Modal

`modal_app.py` trains the same `main.py` on a rented GPU at [modal.com](https://modal.com). Modal bills your account while it builds and trains. Local training works as before.

One-time setup, with the Python you'll run these commands with:

```powershell
py -3.13 -m pip install modal
```

```powershell
py -3.13 -m modal setup
```

For wandb charts, create the secret once: `modal secret create wandb-secret WANDB_API_KEY=<key>`.

To continue the run on your computer, save and quit local training (`Q`), then upload it and start:

```powershell
py -3.13 modal_app.py push
```

```powershell
py -3.13 modal_app.py train
```

(`train --fresh` starts a new model instead.) `Ctrl+C` in that terminal saves and quits; press it again to stop at once without saving. Closing the terminal leaves training running. The other commands:

| Command | What it does |
| --- | --- |
| `stop` | Saves and quits, from another terminal |
| `status` | Whether it's training, and the newest checkpoint on each side |
| `pull` | Downloads Modal's newest checkpoint so you can train it locally again |

Don't train the same run in both places at once: they share one wandb run, and only one of the two results can be kept.

**Customizing:** `modal_config.py` has the GPU, CPU cores, memory, run name and per-Modal overrides of `main.py` settings (e.g. `numGames`).

**Keeping it up to date:** nothing to do. Every `train` uploads your current code, installs `requirements.txt`, and rebuilds the simulator if the C++/Rust changed. The two exceptions: new untracked folders that `main.py` reads go in `UPLOAD_FOLDERS`, and a new top-level Python file or package needs a line in the image in `modal_app.py`.

## Training on Vast.ai

`vast_app.py` trains the same `main.py` on a machine rented at [vast.ai](https://cloud.vast.ai/). It rents, uploads your code and newest checkpoint, builds the simulator and starts training.

One-time setup: make an account, verify your email, add credit, and create an API key on the Keys page. Then:

```powershell
py -3.13 -m pip install vastai
```

```powershell
vastai set api-key YOUR_KEY
```

For wandb charts, set `WANDB_API_KEY` in the terminal you train from (it is copied to the rented machine):

```powershell
$env:WANDB_API_KEY = "YOUR_WANDB_KEY"
```

Then, each time (save and quit local training with `Q` first):

```powershell
py -3.13 vast_app.py train
```

It lists the cheapest matching machines and rents the one you pick. `Ctrl+C` saves, downloads the checkpoints and offers to destroy the instance. Closing the terminal leaves it training **and billing**; run `train` again to resume watching.

**Picking on the website:** you can rent at cloud.vast.ai instead, with one of Vast's own Ubuntu images (such as `IMAGE` in `vast_config.py`; plain `ubuntu` may never get SSH) in SSH mode, at least 60 GB of disk and a host whose max CUDA is 13.0 or newer. Leave its label empty and run `train`: it lists your unlabelled instances and asks which one to use.

| Command | What it does |
| --- | --- |
| `stop` | Same as `Ctrl+C`, from another terminal |
| `status` | The instance, whether it's training, and the newest checkpoint |
| `pull` | Downloads the instance's checkpoints |
| `destroy` | Downloads them, then deletes the instance (`--force` skips the download) |

While `train` is watching it copies the newest checkpoint here every 30 minutes. If training ends and nothing is watching, the instance stops itself after 10 minutes; storage still bills until you destroy it. The GPU (`GPU_NAME`, an RTX 5090 by default), the minimum CPU clock (`MIN_CPU_GHZ`), other machine limits, price cap and per-Vast overrides of `main.py` settings are in `vast_config.py`. Don't train the same run in two places at once.

## Backups

Press `B` while training to save a backup after the current iteration, or set `cfg.tsPerBackup` in `main.py` for automatic ones. Each backup is a folder in `cfg.backupFolder` (relative paths work like the checkpoint folder's, so `out/build/x64-RelWithDebInfo/backups` with `RLMind.exe`) holding:

- `checkpoints/`: the model, its stats, the policy versions, exploiters and best save
- `config.json`: every learner setting, the rewards with their weights, and the env setup
- `source/`: `main.py` and `sim/rewards` as they were when training started

To restore, stop training, move your current `checkpoints` folder away, copy the backup's `checkpoints` folder in its place, and copy `source/main.py` (and any reward files you changed) back. Rebuild `_sim` if you restored reward files. Models from `cfg.externalOpponents` and `cfg.transferFrom` are not copied.

## Credits

Most of this project wouldn't exist without [ZealanL](https://github.com/ZealanL)'s original [GigaLearnCPP](https://github.com/ZealanL/GigaLearnCPP-Leak) and [RocketSim](https://github.com/ZealanL/RocketSim), along with [VirxEC](https://github.com/VirxEC)'s work on RocketSim.

The environment code also uses parts of [RLGym Sim](https://github.com/AechPro/rocket-league-gym-sim), and the thread pool is by Paul Tsouchlos.

RLMind is an unofficial personal rework, so it's not an official continuation of GGL.