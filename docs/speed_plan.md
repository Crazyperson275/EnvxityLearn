# Training speed plan (2026-11-25)

From a performance-engineer pass, reviewed by an RL-engineer pass. Nothing here is implemented.
Prototypes were scratch monkeypatches outside the repo and may no longer exist.

## Measurements

main.py config, copy of checkpoint 8110451230, i9-13900HX, RTX 4070 Laptop at its normal power limit,
processes launched in the background by tooling. SPS = trained steps per second, skill matches included.

| Setup | SPS |
|---|---|
| As shipped | ~118-129k |
| + P1 | ~185-197k |
| + P1..P4 | ~238k (+20-30% over P1) |

Noise: 1-3% within a session window, up to 10% between windows.

## First: GPU power limit (no code needed)

The GPU's enforced power limit was 25 W (default 115 W) during every ~80k SPS stretch of the
2026-11-25 wandb run, and was still 25 W that evening. What sets it is unknown: check the charger,
Dell/AWCC thermal mode and Windows power mode.

    nvidia-smi --query-gpu=enforced.power.limit,power.default_limit,clocks.sm --format=csv

## Agreed changes, in rollout order (one at a time)

| ID | Change | Where | Conditions |
|---|---|---|---|
| P1 | Opt the process out of Windows EcoQoS throttling (`SetProcessInformation`, class 4, `ControlMask=1, StateMask=0`) | `Learner.__init__` | Config flag, Windows only, print the result. A/B in the real launch mode (focused and minimized) while logging the power limit: the gain may be zero in a focused window. |
| P4 | Batched path: launch main + opponent inference, `stepFirstHalf`, sync, fetch | `Learner.collect` | Exactly one `stepFirstHalf` on every path (batched, unbatched, CPU). Add an `EnvSet` `firstHalfPending` guard: first half errors if pending, second half errors if not, `Reset` errors if pending. (+3-7%) |
| P3 | C++ F16C obs gather for `takeEpisodes`, off the collector thread | `learner.py`, `sim/` | One gather worker with its own ~4-thread pool (not `g_ThreadPool`), GIL released. Recycle buffers only after the gather; drain on exploiter switch and shutdown. GCC needs AVX2/F16C flags. About +0.7 GB RAM. Verify bit-identical; 4 threads untested in training. (~+7%) |
| P2 | One stacked forward for same-architecture past versions | `opponents.py`, `collect` | Stack only: no obs adapter, same obs size, no attention, allowlisted modules (Linear+bias, LayerNorm/HalfLayerNorm, ReLU), same shapes, temperature and fp16; buckets of 2+. Otherwise today's per-version actors. `ExploiterOpponents` must initialise `inferUnits` itself; a reused group that leaves a bucket needs an actor built; log-prob check runs per member; win rates stay on `groups`. (+13-20%) |
| P5a | Skill matches: launch both sides, sync once | `versions.py` | Keep the non-graphed fallback; both obs taken before the first half. (~+2% estimated) |
| P7 | `/Ob3 /GL /arch:AVX2` + `/LTCG` | CMake | MSVC only, no `/fp:fast`. Re-check bit-exactness and run `ttp_bench` suite R. (~1-2% estimated) |
| - | Log the enforced GPU power limit, warn when far below default | `learner.py` | Off the main and collector threads, subprocess timeout, silent without `nvidia-smi`, log to wandb. |
| - | Optional: drop `.float()` on fp16 obs | `ppo.py` | Teacher pull must still get `obs.float()`. Only 0.2-0.7%. |

## Learning impact

Measured over 36-iteration windows: mean sample lag 3.25 updates as shipped, 3.66 with P1-P4; mean KL
(.0029), clip fraction and explained variance unchanged. Short windows cannot detect a few percent of
per-step learning efficiency. After rollout watch mean KL (investigate if sustained above .0035), clip
fraction (above .035), explained variance, Elo and opponent win rates.

P2 changes opponent action probabilities slightly (total variation 1.5e-4 mean); opponent rows are not
trained on.

## Rejected

More games (2048 raised mean KL and clip fraction), fewer past opponents, higher PossessionReward
`stepInterval`, skill matches on their own thread, collection-time values, a smaller net, Rust
`target-cpu=native` (changes the sim, no gain), turning overlap off, changing env thread count.

## Found on the way (not speed)

- `WavedashReward` / `WalldashReward` (`sim/rewards/CommonRewards.h:121,140`) pay `prev speed - speed`,
  so only speed *lost* on landing is rewarded.
- A one-sample leftover minibatch gives a NaN advantage std (`learn/ppo.py:502`, from reading).
