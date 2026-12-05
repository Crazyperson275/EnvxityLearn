# Training speed plan (2026-11-25)

> Historical: `file:line` references are as of the date below and no longer match the code.

From a performance-engineer pass, reviewed by an RL-engineer pass. P1-P5a and P7 were implemented on
2026-11-26; the optional `.float()` removal was not. Everything below the next section is the plan as
written before that, measured at 500k steps per iteration.

## Implemented: results (2026-11-26)

main.py as of that day (1M steps per iteration), checkpoint copy, GPU otherwise idle, 20 iterations per
run, 3 alternating pairs: **old 214-217k SPS, new 266-268k SPS (+24%)**. Mean KL (.00267 vs .00273),
clip fraction (.0243 vs .0250) and explained variance unchanged within run-to-run spread. The learn side
is now the slower one (collector idle ~0.4 s per iteration).

P1 gave no measurable gain in these tool-launched runs (264-268k with it off too), unlike the +55% above.

Passed: bit-identical trajectories old vs new module (kickoff starts, `PossessionReward` included);
`takeEpisodes` bit-identical to the old code with gathers pending; half-step guard; every opponent player
gets its own version's policy over 150 re-picks, including unstackable ones; behaviour and opponent log
prob checks on batched, unbatched and overlap-off runs; a CPU run (behaviour check only compiled the
eager path); `bench/exploiter_smoke.py` (all); `ttp_bench` suite R with the new flags.

Not checked: Linux/Modal build of `sim/Gather.cpp`, distillation end to end, `consume_equiv.py` (the
only change to training math code is `policyProbs` calling the new `maskedProbs`).

In overlap mode `Timing/Take Episodes` is now only the planning; `Timing/Learner Gather Wait` is new.
Stacked opponents differ from per-version forwards by total variation 2.4e-4 mean (1.0e-3 before the
norm was moved to fp32), about the same as changing batch size.

## Measurements

main.py config, copy of checkpoint 8110451230, i9-13900HX, RTX 4070 Laptop at its normal power limit,
processes launched in the background by tooling. SPS = trained steps per second, skill matches included.

| Setup | SPS |
|---|---|
| As shipped | ~118-129k |
| + P1 | ~185-197k |
| + P1..P4 | ~238k (+20-30% over P1) |

Noise: 1-3% within a session window, up to 10% between windows.

## Agreed changes, in rollout order (one at a time)

| ID | Change | Where | Conditions |
|---|---|---|---|
| P1 | Opt the process out of Windows EcoQoS throttling (`SetProcessInformation`, class 4, `ControlMask=1, StateMask=0`) | `Learner.__init__` | Config flag, Windows only, print the result. A/B in the real launch mode (focused and minimized) while logging the power limit: the gain may be zero in a focused window. |
| P4 | Batched path: launch main + opponent inference, `stepFirstHalf`, sync, fetch | `Learner.collect` | Exactly one `stepFirstHalf` on every path (batched, unbatched, CPU). Add an `EnvSet` `firstHalfPending` guard: first half errors if pending, second half errors if not, `Reset` errors if pending. (+3-7%) |
| P3 | C++ F16C obs gather for `takeEpisodes`, off the collector thread | `learner.py`, `sim/` | One gather worker with its own ~4-thread pool (not `g_ThreadPool`), GIL released. Recycle buffers only after the gather; drain on exploiter switch and shutdown. GCC needs AVX2/F16C flags. About +0.7 GB RAM. Verify bit-identical; 4 threads untested in training. (~+7%) |
| P2 | One stacked forward for same-architecture past versions | `opponents.py`, `collect` | Stack only: no obs adapter, same obs size, allowlisted modules (attention models: same architecture, via `VmapStackedPolicy`) (Linear+bias, LayerNorm/HalfLayerNorm, ReLU), same shapes, temperature and fp16; buckets of 2+. Otherwise today's per-version actors. `ExploiterOpponents` must initialise `inferUnits` itself; a reused group that leaves a bucket needs an actor built; log-prob check runs per member; win rates stay on `groups`. (+13-20%) |
| P5a | Skill matches: launch both sides, sync once | `versions.py` | Keep the non-graphed fallback; both obs taken before the first half. (~+2% estimated) |
| P7 | `/Ob3 /GL /arch:AVX2` + `/LTCG` | CMake | MSVC only, no `/fp:fast`. Re-check bit-exactness and run `ttp_bench` suite R. (~1-2% estimated) |
| - | Optional: drop `.float()` on fp16 obs | `ppo.py` | Teacher pull must still get `obs.float()`. Only 0.2-0.7%. |

## Estimated learning impact (RL reviewer, 2026-11-26)

No per-env-step learning effect has been **measured** for any item. The per-step column is judgement.
For scale: a 1.85x speedup would only be cancelled by a 46% loss per step (1.2x: 17%).

| Change | Learning per env step (judgement) | Mechanism | Speed | Learning per wall hour |
|---|---|---|---|---|
| P1 | 0 to -2% | lag +0.28 updates | 0 to +55% | 0 to +55% |
| P4 | 0 to -0.5% | lag ~+0.03 | +3-7% | +2-7% |
| P3 | 0 to -0.5% | lag ~+0.04, data bit-identical | ~+7% | ~+6-7% |
| P2 | 0 to -1% | lag ~+0.08, opponent probs and RNG order | +13-20% | +12-20% |
| P5a | 0 | rating games only | +1-2% | +1-2% |
| P7 | 0 | bit-exact (kickoff starts only) | 0-2% | 0-2% |
| drop `.float()` | 0 if bit-equal | none | 0.2-0.7% | same |
| **P1-P4 together** | **0 to -3%** (-5% not ruled out) | lag +0.41 | 1.85x | **+75% to +85%** |
| P2-P4, if P1 gains nothing | 0 to -2% | lag | 1.2-1.3x | +15% to +30% |

Only the lag of P1 and of P1-P4 was measured; the split among P2-P4 is assumed.

Rejected items, per step: 2048 games -3 to -15%; `numOpponents` 1 0 to -5% plus exploitability risk;
`stepInterval` 8 0 to -5%; collection-time values -2 to -15%; smaller net not estimable. P5b was rejected
for rating and `best`-save correctness, Rust native for giving no speed.

Pinning these down by A/B (3 runs per arm, head-to-head, at 238k SPS) takes about 84 hours to detect 10%,
170 hours for 5% and 420 hours for 2% (lower bounds): not worth running. A cheap mechanism check instead
(~20 GPU-minutes on an idle machine): alternate old and new code in ~100-iteration windows from a
checkpoint copy and compare mean KL, clip fraction and a `Lag/Mean` metric.

## Learning checks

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

- A one-sample leftover minibatch gives a NaN advantage std (`learn/ppo.py:502`, from reading).

The dash rewards were changed to pay for speed gained after these measurements: re-baseline mean KL
and explained variance before using them to judge the speed changes.
