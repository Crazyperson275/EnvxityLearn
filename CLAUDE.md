# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

RLMind: a personal rework of GigaLearnCPP, a Rocket League PPO training framework. The environment/simulation is C++ (RocketSim v3, written in Rust, bridged to C++), exposed to Python via nanobind as the `sim` module; the learning loop (PPO, distillation, opponent pools) is Python/PyTorch. Local training is Windows x64 (MSVC, `.bat` scripts); the `_sim` module and `learn/` also build and run on Linux for Modal.

## Requirements

Python 3.11 per the README (the working interpreter here is `C:\Users\tyler\AppData\Local\Programs\Python\Python313\python.exe`; the default `python` on PATH is 3.10 and cannot load `_sim`), VS2022 C++ build tools, Rust 1.95+, CMake + Ninja, and (for GPU training) an NVIDIA GPU; Python packages are in `requirements.txt`. `collision_meshes` come from RLArenaCollisionDumper.

## Build

The Rust RocketSim (`RocketSim/`, with the C bridge in `sim/rocketsim/bridge.rs`) is built by cargo into `rsbridge.lib`, which CMake links into the `_sim` nanobind module (`sim/_sim*.pyd`, output straight into `sim/`). `RLMind.exe` is a tiny launcher that embeds Python and runs `main.py`.

```powershell
.uild.bat                                        # everything below, from any shell (finds VS, configures on first run)
cmake --preset x64-RelWithDebInfo                  # configure (Ninja + cl.exe; run from a VS2022 x64 dev shell)
cmake --build out/build/x64-RelWithDebInfo         # builds rsbridge, _sim, RLMind.exe
.\build_pgo.bat                                    # profile-guided _sim (bit-identical, faster; own dir out/build/pgo, bench/pgo_workload.py)
```

`_sim` must be rebuilt after any change to `sim/**/*.cpp|h` or the Rust sources; a running training process keeps the old `.pyd` loaded. `collision_meshes/` (gitignored) must be present at the repo root.

## Run

```powershell
python main.py        # training: edit makeEnv() and the configure*() functions in main.py directly
```

`main.py` is the config file: rewards, terminals, obs builder, action parser, mutators, and all hyperparameters live there. There is no CLI or config file. Checkpoints go to `cfg.checkpointFolder` (`checkpoints/`, gitignored; the paths in `main.py` like `out/build/x64-RelWithDebInfo/...` are relative to the repo root). `cfg.renderMode = True` plays the newest save into RocketSimVis (`RocketSim/rocketsim-vis`, UDP port 9273) instead of training.

Two reward-viz scripts: `bench/reward_viz_check.py` checks that `getRewardViz()` values sum to the aggregated rewards; `bench/reward_viz_gui.py` sends render/reward packets to a running RocketSimVis (start it first). Run both with the Python313 exe from the repo root.

## TimeToPos benchmark

`bench/ttp_bench.cpp` scores `sim/rewards/TimeToPos.h` (row `v1`) against real RocketSim rollouts and against two frozen baselines, `bench/legacy/TimeToPos_v0.h` (`v0`) and `bench/legacy/TimeToPos_v1.h` (`pre`, commit d8c1662 before the aerial rework), and times them. Build with `bench\build_ttp_bench.bat` from the repo root (needs the prebuilt `rsbridge.lib`), then run:

```powershell
out\ttp_bench.exe GOAXER      # suites: G ground, O off-facing, A airborne spawn, X aerials, E end-to-end (+ pruning check), R reward parity
$env:TTP_SEED=7; out\ttp_bench.exe G   # other scenario set; TTP_DUMP=1 prints per-case rows
```

Suite X (`bench/suite_x.inc`) is the aerial benchmark: per scenario it searches strong arrival-time aerial policies in RocketSim; its truth is cached in `out/ttp_cache_X_<seed>_<n>_v<version>.bin` (bump `X_CACHE_VERSION` after changing the harness). Suite H is the old scripted aerial suite and does not grade aerials (its controller reaches few targets). Tools: `Y` traces one X case (`TTP_XI`), `J`/`Q` probe the jump profile and air rotation the aerial model's constants come from. `docs/aerial_timetopos_plan.md` has the aerial test plan, findings and results. Rollout gotchas: `SetState` leaves `flipTime = 0`, which pitch-locks air control for 0.3s (set it high), dead boost pads re-arm after their normal cooldown (re-kill them), and keep cars away from the ball's default spawn at the center.

Last results are in `bench/results/`; `TimeToBall` calls the shared `timeToBallScan` in `TimeToPos.h`, so the bench exercises the production code path.

## Modal

`modal_app.py` (settings: `modal_config.py`, usage: README) trains `main.py` on Modal. It builds `_sim` on Linux, so keep C++ portable (GCC needs explicit standard includes; `RLMind.exe` is `WIN32`-only in CMake). A new top-level Python file or package must be added to its image. It wraps `main.Learner` to apply `modal_config.OVERRIDES` and to set `learner.quitEvent` (the non-keyboard 'Q'), so `main.py` has to keep building its learner through that name. `RLMIND_THREADS` sets the global env thread pool size. Run it with `py -3.13`; it spends the user's money, so don't start it unasked.

## Vast.ai

`vast_app.py` (settings: `vast_config.py`, usage: README) rents a Vast.ai machine, uploads the code over SSH (add new top-level Python files to `codePaths()`), builds `_sim` there and runs `main.py` through the same `main.Learner` wrapping as Modal. `bench/vast_check.py` tests it without renting (WSL stands in for SSH). Running `vast_app.py train` spends the user's money, so don't start it unasked.

## Tests

There is no pytest/unittest harness and no lint config. The `tests/` folder (standalone Python test scripts, C++ probes, `build_sim.bat`) was deleted from the working tree by the user; it is still in git history (`git show HEAD:tests/<file>`) but treat it as absent unless restored.

- All the Python checks below: `python bench/run_checks.py` (Python313; `--consume` adds the slow consumption check).
- C++ refactors: `bench/golden_equiv.py --save out/golden_base.npz` with the reference `_sim`, `--compare` after rebuilding (bit-exact obs/rewards/terminals).
- Known stale: `aerial_distance_test.exe` passes 39/52, its expectations predate the current `AerialDistanceReward`.
- Rust equivalence tests: `cargo test --manifest-path sim/rocketsim/Cargo.toml`.
- Estimator accuracy/speed: the TimeToPos benchmark above.
- `AerialDistanceReward` unit tests (hand-built GameStates, no arena): `bench\build_aerial_test.bat`, then `out\aerial_distance_test.exe`. `bench\aerial_test_viz.py --launch` (Python313) replays them in RocketSimVis with a per-touch log; `--port 9274` when another process holds 9273 (RocketSimVis reads `RSVIS_PORT`).
- Consumption (value pass + GAE + PPO learn) equivalence/speed: `bench/consume_equiv.py` runs the real `Learner.consume()` on a synthetic main.py-shaped iteration. `--save out/consume_base.pt` records a reference, `--compare` checks post-step params/metrics against it; `--stock-ln` (autocast fp32 LayerNorm) and `--fp32` are the baselines/yardsticks, `--optim muon` times the Muon optimizer. Run with the Python313 exe.
- Exploiter phases: `bench/exploiter_smoke.py` (Python313; `--only seq|resume|overlap`) runs a tiny real Learner through phase start/end in both loops. It checks the bit-identical main restore, publishing and the PFSP floor, and quit-mid-phase resume.
- Muon optimizer: `bench/muon_check.py` (Python313) checks Newton-Schulz orthogonality, Muon/Adam param routing, the RMS-matched step size, GradScaler inf-skips and checkpoint loads (incl. Adam save -> Muon run).
- Skill ratings: `bench/bradley_terry_check.py` (Python313) checks the Bradley–Terry fit, the history save/load and early stop on synthetic results.
- PFSP: `bench/pfsp_check.py` (Python313) checks reselect timing, staleness (picker only), the zero-share exploiter fallback and that an episode which changed opponents isn't counted.
- EnvixityObsPadded layouts: `bench/envixity_obs_check.py` (Python313) checks the flat ballPred tail, the attention token layout, the attention -> flat gather adapter, the ball pred tokens (vs `GalactusObs`), the orange mirror and `loadPPO` of a flat save in the attention env, all on the same states.
- Stacked attention opponents: `bench/stacked_check.py` (Python313) checks the attention `stackSignature`, `VmapStackedPolicy` log probs per member (eager and CUDA graph) and times it against per-version actors.
- Version loading: `bench/versions_load_check.py` (Python313) checks that `PolicyVersions.load()` sets rejected versions aside instead of deleting them, stops on transient errors, and that a one-sample minibatch normalizes without NaN.

## Architecture

**C++ side (`sim/`, namespace `RLGC`)** — the GGL-style env framework:
- `EnvSet` owns many `Arena`s (one per game, stepped in parallel by `util/ThreadPool`) and a batched `GameState` that is shared with Python as zero-copy numpy views (`bind/Common.h`: `View`/`ToArray` helpers; `bind/StateExport.cpp`: `GetStats` for per-player/per-game metrics). `GAE.cpp` computes advantages/returns in C++.
- Ball prediction: exactly one `BallPredTracker` per arena, made by `EnvSet` and handed out as `GameState::ballPred`. Rewards and obs builders that read it declare `GetBallPredTicks()` and call `UpdatePredFromArena()` before reading (a no-op when already current); never make a second tracker.
- `obs/EnvixityObsPadded` has opt-in `ballPred` (5 predicted ball samples, 0.25-2s; one token in attention mode) and `attention` (query + typed tokens for `ppo.attention`, version `envixityattn:*`; `:3` = ballPred, the retired `:2` had 5 pred tokens) flags. Fewer tokens is what makes the encoder cheaper (folding the K|V LayerNorm and replacing the einsums were tried: no inference gain, slower training). A flat `envixityobspadded:1` model plays/teaches in the attention env through `makeEnvixityAttnGather` (`learn/obsadapters.py`) (same `maxPlayers` only; `loadPPO` allows that pair). Attention past versions stack through `VmapStackedPolicy` (`torch.func.vmap` over the members' weights, `learn/stacked.py`).
- Pluggable per-env components, each in its own dir and bound in `bind/Components.cpp` (`Bind.cpp` is only the module entry): `obs/` (ObsBuilder), `actions/` (ActionParser; `LookupTableAction` is the discrete action set), `rewards/`, `terminals/`, `mutators/` (state setters). **Adding a new component means defining it in its header and registering it in `bind/Components.cpp`**, then rebuilding `_sim`.
- `sim/rocketsim/*.cpp|h` is the C++ wrapper over the Rust sim's C ABI (`bridge.rs`); `rewards/TimeToPos.h` is the analytic time-to-position estimator behind `PossessionReward` (see `docs/possession_timetopos_improvements.md` for its validation history and known limits).
- `sim/__init__.py` re-exports `_sim` and defines the plain-Python `Env` object that `makeEnv()` returns (rewards as `(reward, weight)` pairs, terminals, obs builder, etc.); `PyEnvSet` in `bind/Common.h` keeps these Python objects alive.

**Python side (`learn/`)**:
- `learner.py` — `Learner`: setup and the main loop (collect via `EnvSet` → GAE → PPO update), wandb metrics. Its parts are mixins: `collect.py`, `consume.py` (value pass, GAE, learn), `overlap.py` (overlapped collect/learn thread), `checkpoint.py`, `render.py`. `config.py` holds `LearnerConfig`. `stepCallback` in `main.py` adds custom metrics from `envSet.getStats()`.
- `ppo.py` — `PPO`/`PPOConfig` and checkpoint loading, mixed precision. `models.py` is the MLP/attention networks, `actors.py` CUDA-graph inference, `stacked.py` the stacked past-opponent forward, `gputiming.py` GPU pacing. `entropy.py` / `kl.py` are adaptive controllers for entropy scale and KL-targeted LR; `rewardschedule.py` ramps reward weights over steps.
- `muon.py` — `MuonAdamW`, selected per model with `ModelConfig.optim = "muon"` (settings in `PPOConfig.muon*`): one optimizer per model whose Muon groups hold the hidden 2D Linear weights and whose Adam groups hold the input layer, the logit/value heads, biases and LayerNorm (`PPO.muonLayerRoles` decides). The Muon step is RMS-matched to Adam (0.2·sqrt(max dim)), so it runs on policyLR/criticLR × `muonLRScale`. Changing `optim` on resume restarts that model's optimizer state instead of refusing the checkpoint.
- `backup.py` — `Backups`: the 'B' key / `cfg.tsPerBackup` copy the newest checkpoint (+ versions, exploiters, best), the resolved config and the startup `main.py` and `sim/rewards` into `cfg.backupFolder`.
- Speed-critical contracts: every env step is one `stepFirstHalf()` then one `stepSecondHalf()` (`EnvSet` throws otherwise); in overlap mode `takeEpisodes` copies on a gather worker (`takeEpisodesAsync`, C++ `sim.gatherRows`), so step buffers are recycled only after the copy and `drainGathers()` runs before a phase switch; past versions with the same architecture act through one stacked forward (`StackedPolicy`, or `VmapStackedPolicy` for attention, `PastOpponentManager.inferUnits`; `stackSignature` is an allowlist for flat models, so a new layer type or activation there falls back to per-version actors). See `docs/speed_plan.md`.
- `versions.py` (+ `skillmatch.py`, `externals.py`) / `opponents.py` — saved policy versions, Bradley–Terry Elo skill tracker (all goals kept as head-to-head results per `tsPerVersion` period and refitted jointly by `bradleyterry.py`; history lives in the checkpoint's `stats.json`, and `earlystop.py` compares periods under the latest fit), past-opponent games (orange side plays an old version), PFSP sampling, and external opponents loaded from other runs' `models.pt` (possibly other architectures/team sizes via obs adapters).
- `galactus.py` — GalactusV2 as an external opponent (list `GalactusV2/rlbot` in `cfg.externalOpponents`; only the two `.lt` files are read). It acts every 8 ticks with delay 7 whatever the env runs at (needs tickSkip/actionDelay 4/3 or 8/7) from `sim.GalactusObs`, built via `EnvSet.setAltObs()` for just the players it drives. `GalactusV2/` is the bot's own C++ source, not part of this build.
- `exploiter.py` — AlphaStar-style main exploiter phases (`cfg.exploiter`). Every `everySteps`, `ExploiterPhase` saves the main checkpoint and snapshots the full main state in memory (`ppo.state()` + controllers). It then swaps `Learner.opponents`/`trainMask` so blue trains in every game against a frozen main copy on orange (`ExploiterOpponents`). The live model is the exploiter and starts from the main weights. Main timesteps, schedules and version saves are frozen during the phase. At the end it publishes to `checkpoints/exploiters/<mainTs>/` (loaded into the pool as externals with an `exploiter` flag). On the main side, exploiters play their own slice of the past-opponent games: `pfsp.exploiterFloor` while any is unbeaten, `exploiterCheckShare` once all are beaten. Exploiters are picked by (1-winRate)², with a slow `exploiterEma` from a 50% prior, then restores the main state in place. Switches only run with no collector thread alive (overlap mode stops and respawns it) and call `Learner.resetAllGames()`. A mid-phase quit saves `exploiters/current/` (also written when a phase starts), and a restart resumes from there. `exploiters/phases.jsonl` logs every finished phase, published or not.
- `distill.py` — transfer learning: a frozen teacher model (path in `cfg.transferFrom`, may be a different team size via `makeObsAdapter` in `obsadapters.py`) pre-trains the fresh student by distillation, then an optional KL "teacher pull" term is added during PPO. Ignored when resuming a checkpoint.

**`rlbot/`** — standalone RLBot v4 bot that loads a checkpoint's `models.pt` (copied into `rlbot/model/`) and mirrors the training obs/action code in Python (`obs.py`, `lookup_table_action.py`). It only runs flat `AdvancedObs` 1v1 checkpoints (not main.py's current attention model). Changes to obs builders or the lookup action table in C++ must be mirrored here.

## Conventions

- Python files mix 4-space and tab indentation (e.g. top of `learner.py`); match the surrounding code when editing.
- `.zcode/` holds another tool's plans/backups; not part of the project.
