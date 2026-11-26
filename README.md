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

- Python 3.11
- VS2022 w/ C++ build tools
- Rust 1.95+
- CMake & Ninja
- An NVIDIA GPU for CUDA training (CPU also works, just a lot slower)

The Python packages are in `requirements.txt`. You'll also need Rocket League's `collision_meshes`, which you can get using [RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper).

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