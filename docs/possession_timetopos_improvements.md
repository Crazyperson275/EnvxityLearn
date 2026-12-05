# Possession / TimeToPos improvement list — ranked by impact

> Historical: the `tests/` files cited here have since been deleted (see git history), and `file:line` references are as of the date below.

Audit date: 2026-11-07. Report-only audit of `sim/rewards/TimeToPos.h` (`timeToPos`,
`timeToPos3D`) and `PossessionReward::TimeToBall` (`sim/rewards/CommonRewards.h`):
accuracy and speed improvements, ranked most → least impactful.

**UPDATE 2026-11-07 (later same day): items 1–5 IMPLEMENTED and validated.** Results
at the bottom of each item; new validation suites added to tests/time_to_pos_test.cpp
(Suites 4b/5/6) and tests/possession_scan_test.cpp (airborne scenarios). `_sim` still
needs a rebuild at the next training restart (training was running when the fixes
landed).

**Baseline facts anchoring the estimates**

- Live run: `main.py:25` → `(sim.ZeroSumReward(sim.PossessionReward(stepInterval=2), 1, 1), 0.25)` —
  possession active every 2nd step, weight 0.25, zero-sum.
- The 2026-11-07 i=0 spurious-touch fix (`TimeToBall` bound now gates every sample)
  is in source but `_sim` still needs a rebuild at the next training restart.
- Estimator validated mean error 0.094s vs rollouts — but every test scenario spawns
  the car **grounded and facing the target** (`time_to_pos_test.cpp:326-331`,
  `possession_scan_test.cpp:334-343`). Items 1/2/5 below live entirely outside that
  validated coverage.
- Per-call costs (tests/timetoball_scan_bench.cpp): ground-chase TimeToBall ≈ 0.5–3µs,
  aerial/unreachable ≈ 12–43µs. Env step ≈ 2.5ms total; no per-reward profiling exists.

---

## 1. Airborne cars: no land-then-drive fallback — ACCURACY, biggest impact

**Where:** `TimeToPos.h:228` — `if (!car.airborne && height <= reachRadius + 60)` gates
the ground route; airborne cars get only the weak aerial glide (66.7 uu/s² accel, boost
gated on nose pointing up).

**Current behavior:** a car mid-dodge/fall chasing a low ball gets the graze penalty
(+0.15s at closest approach) or 9999 UNREACHABLE, when the real answer is
"land, then drive" ≈ 0.5–2s.

**Impact:** HIGH. Airborne states are constant in play (dodges/jumps); magnitude up to
9999-vs-~1s — flips "can't contest" to "can contest", the largest possible
possession-label change, hitting both teams via the zero-sum wrap.

**Fix sketch:** two-phase estimate — ballistic descent to rest height from current vz,
landing point = pos + v_xz·t_land, then `timeToPos` from there with the current
horizontal speed toward the target; min() with the aerial route.

**IMPLEMENTED** (as `groundDriveTime` + the land-then-drive block in timeToPos3D;
aerial exits now take min with landDriveT, and the aerial loop early-exits past it).
**Validated: Suite 6 mean error 0.040s, p50 0.019s, max 0.154s across 32 airborne
spawn cases; 0 reachability mismatches.** Known limitation found by the new
possession_scan_test airborne scenarios: hard flat landings (impact ≳ 500 uu/s) can
chaotically tumble the car in RocketSim (facing lost, ~2.5s recovery); the land-drive
route models the clean landing and can overestimate reachability there. Zero-angular-
velocity spawns make the tumble nondeterministic across otherwise-identical cases.

## 2. Ground route rotation model: rotTime blows up for slow off-facing cars — ACCURACY

**Where:** `TimeToPos.h:239-240` — `rotTime = ang / (computeTurningRate(v) + FLT_EPSILON)`;
turn rate = v·k(v) → 0 at v≈0 → rotTime ≈ 1e7s for a stationary car facing even 45° off.

**Current behavior:** boost/flips are gated on `t >= rotTime` → a slow off-facing car
gets no boost for the whole simulation → throttle-only cruise at ~1410 → arrival
overestimated ~0.7–3s (3000uu: ~2.9s vs ~1.9s boosted). Also unvalidated: during
rotation the model accelerates toward the target, while a real off-facing car
throttles away/brakes.

**Impact:** HIGH-MEDIUM. Slow off-facing states are constant (post-50/50 stops, bumps,
recoveries); seconds-level errors flip possession labels.

**Fix sketch:** distance-to-turn closed form — at low speed the car completes θ rad
after covering ≈ θ/k(v) uu (45° ≈ 114uu ≈ 0.4s from standstill); optionally a
cos(ang_remaining) factor on closing progress during rotation; new off-facing
ground suite.

**IMPLEMENTED** (arc-length rotTime via a recursive `timeToPos` call at the turn
speed; per-tick decaying-angle cos progress factor so the car circles instead of
driving away — net turn displacement ≈ r·sin(θ0); brake-during-rotation when moving
away; turn arc estimated at post-brake speed when the car brakes first).
**Validated: Suite 5 (24 off-facing ground cases, yaw 45/90/180°) mean 0.171s /
p95 0.548s / max 0.613s, better than the old formula on every statistic
(old: 0.306/0.973/1.040).** First cut with a constant cos factor was WORSE than old
(mean 0.68) — the decaying angle was required. Residual worst cases are
moving-away + 180° turns (~0.5s overestimate; the real car brakes then turns from
near-standstill at a tighter radius than the arc model assumes).

## 3. Flip policy ignores boost — ACCURACY, policy change

**Where:** `TimeToPos.h:47` — `ShouldFlip(vel)` flips at ≥1410 uu/s even with 100 boost.

**Current behavior:** model flips when boosted driving is far faster (991 uu/s² vs
flip: +500 once, 1.5s at 66.7, ×0.85 landing) → arrival overestimated ~0.2–0.6s for
boosted cars in [1410, 1800) (8000uu: ~4.3s flip vs ~3.65s boost).

**Impact:** MEDIUM-HIGH. High frequency (boosted supersonic-ish approaches are
constant), moderate magnitude; flips close possession comparisons.

**Fix sketch:** `ShouldFlip(vel, boost)` — flip only when boost ≈ 0 (threshold ~10–15,
tunable). Validation is cheap: the rollout harness already consults ShouldFlip for its
flip decision (`time_to_pos_test.cpp:370`), so truth and model change together.

**IMPLEMENTED** (`ShouldFlip(vel, boost)` with `FLIP_BOOST_MAX = 12`; harness passes
the car's boost). Suite 1 (the flip-heavy suite) improved: mean 0.087 → 0.082, max
0.720 → 0.440. Threshold is tunable — the model matches the harness under whatever
policy ShouldFlip encodes, so the constant only controls the modeled policy's
quality, not model-vs-truth error.

## 4. Closed-form ground lower bound in TimeToBall — SPEED, value-identical

**Where:** `CommonRewards.h:362` — ground bound `gap/2300` assumes instant supersonic;
weak for slow cars → samples pass the bound and each pay a capped timeToPos3D
(~0.5–3µs wasted each).

**Fix:** optimistic cover integral — linear-ODE boost ramp from current speed
(dv/dt = 2591.667 − 1.0286·v, cap 2300, boost-out at τ), invert cover(t) = gap.
Strictly tighter, still a valid lower bound → pruning stays exact (scan-bench
`--verify` must stay 0/3000 mismatches).

**Impact:** ~10–25% off the sweep in ground-chase states; small overall (sweep is a
fraction of the 2.5ms env step, and the live run already halves sweeps at
stepInterval=2). Zero reward-value change.

**IMPLEMENTED** (`groundCoverProgress` + shared `arrivalLowerBound` in TimeToPos.h;
production `TimeToBall`, possession_scan_test and the scan bench all call the one
shared helper — the duplication that caused the i=0 divergence is gone). Two
soundness holes were caught by the scan-bench `--verify` during development and
fixed: (1) the cover must be compared against the horizontal drive distance, not
the 3D gap; (2) the no-flip cover is invalid for flip-capable cars — the bound now
only applies when `boost > FLIP_BOOST_MAX` (flip deterministically false), and
airborne cars take the min with an exact land-drive lower bound (a hopeless aerial
saturates at 9999 while the drive route still arrives). **scan bench --verify:
0/3000 mismatches; exact pruning confirmed.**

## 5. Aerial route ignores yaw facing — ACCURACY

**Where:** `TimeToPos.h:321` ("yaw facing is folded into the jump delay") — fixed
10-tick ground run regardless of facing, then boost along the line.

**Current behavior:** car facing 90–180° off a high target → aerial time
underestimated ~0.3–1s (real yaw time unaccounted).

**Impact:** MEDIUM. Moderate frequency (aerial contests from odd facings);
underestimates arrival ("arrives sooner than possible").

**Fix sketch:** jump at max(AERIAL_JUMP_DELAY_TICKS, yawTicks), yawTicks =
ang/turnRate(v); add off-facing aerial cases to Suite 4.

**IMPLEMENTED** (the aerial ground run extends to max(fixed delay, yaw-arc time);
the truth harness now jumps when facing within ~15° after the delay). Suite 4b's
z=500 cases could not validate numerically — the scripted aerial controller never
reaches a 500-high target from a 90° start within 5s (the same pre-existing
aerial-band disagreement Suite 4 shows at z=500, present before these changes);
z=900 cases agree unreachable in both. The yaw delay itself shifted the "lateral
pass" scan scenario by only +16ms (more realistic).

## 6. Supersonic tail skips a pending flip's landing scrape — ACCURACY, narrow

**Where:** `TimeToPos.h:108` early-return. If the flip kick clamps to 2300 (decision
speed 1717–1800 with a few boost), the early-return cruises at 2300 forever, missing
the ×0.85 landing scrape → ~15% underestimate of the remaining time in that band.

**Impact:** SMALL. **Effort:** ~30m.

## 7. Dead param + write-only vectors — CLEANUP, value-neutral

- `kickoffScale` stored (`CommonRewards.h:435`) but never read; binding default 10
  (`Bind.cpp:503`) ≠ C++ default 0 — silently inconsistent, a trap if ever wired
  (kickoff ×10 remains deferred by design).
- `orangeTimes`/`blueTimes` are write-only scratch (no reads anywhere) — deletable.

**Impact:** none today; prevents future confusion. **Effort:** trivial.

---

## Verification approach when items get implemented

- Extend `tests/time_to_pos_test.cpp` with off-facing ground, airborne-spawn, and
  off-facing aerial suites; flip-policy cases update automatically via ShouldFlip.
- Use `possession_scan_test.cpp`'s unused `aerialCar` field for airborne end-to-end
  truth scenarios.
- Re-run `tests/build_scan_bench.bat` → `out\timetoball_scan_bench.exe --verify`
  (pruning exactness) after item 4.
- Add a churn probe counting how many seeded states flip the `minOrange < minBlue`
  comparison before/after each accuracy fix — quantifies the reward change.
- Rebuild `_sim` only when training is stopped (the i=0 fix is also pending that).

## Results after implementing items 1–5 (2026-11-07)

- `tests/time_to_pos_test.cpp` TOTAL (497 cases): mean error 0.202s → **0.093s**
  (53% better than the legacy estimator), now covering off-facing and airborne
  regimes the old model never validated.
- Suite 6 (airborne land-then-drive, 32 cases): mean **0.040s** / max 0.154s.
- Suite 5 (off-facing ground, 24 cases incl. 180° turnarounds): mean **0.171s** vs
  old-formula 0.306s — better on mean/p50/p95/max.
- `possession_scan_test`: all pre-existing scenarios unchanged; 3 new airborne
  scenarios (1 clean, 2 exposed the hard-landing tumble limitation above).
- `timetoball_scan_bench --verify`: pruning exact, 0/3000 mismatches.
- `verify_i0_bug` regression: exit 0.
- **Churn probe** (1500 seeded random 1v1 states, real PossessionReward): possession
  labels flipped on **40.3%** of states. Before the fixes 83% of states were
  "both unreachable" (the rotTime blowup + i=0 bug) and the reward defaulted to
  blue 92% of the time; after, 9.8% unreachable and teams split ~53/47. The old
  signal was mostly a constant default; the new one discriminates. Expect the
  possession reward's character in training to change materially.
- `_sim` NOT rebuilt (training running) — rebuild at the next restart.

## Randomized end-to-end audit (2026-11-08, measurement only)

`tests/accuracy_audit.cpp` (300 seeded random 1v1 states): per-car scan time (real
PossessionReward, uncapped single-car states) vs a real RocketSim lead-pursuit chase;
decision agreement vs the true first-contact winner.

Key numbers (IMPORTANT caveat: the truth controller is a naive bot — no ground
dodges, naive aerials — so "signed error" conflates model optimism with controller
weakness; the model is an OPTIMISTIC estimator by design):
- Comparable cases (both model and chase reached the ball): 222, mean |err| 1.046s,
  signed mean **-1.016s** (the model beats the naive bot by ~1s — mostly the bot's
  weakness on mid/high balls; curated fair-policy suites show 0.093s).
- Ball low (z≤227): n=40, mean 0.355, signed -0.262 — the cleanest regime.
- Hard-landing split: impact >450 → signed **-2.27s** (n=9) vs soft landing -0.25s
  (n=69) → the tumble costs ~2.0s of extra optimism, confirming the scan-test finding.
- Reachability: 4 missed (pred 9999, reachable), 271 overclaimed (pred finite,
  naive chase failed) — overclaims are dominated by naive-controller failure, but
  include the (150,210] ground-gate band and the z=500 aerial band.
- **Decision agreement: 70.1%** of 164 decided states pick the same winner as the
  true first contact (136 states truly unreachable by the naive chase).
- Ground-gate band prevalence: 37% of sampled cars have some scan sample with the
  ball at relative height (150,210] — where the ground route provably claims touch
  despite the ball being >150 above the car center (impossible without jumping).
- Speed: PreStep = **162.6µs per 2-car sweep** (interval 1) on random states
  (~80µs/TimeToBall — 10x the curated-scenario average; off-facing inner rotTime
  sims + airborne land-drive+aerial per sample are the hot parts).

## Out of scope but bigger

If iteration speed is the real goal, the speed-roadmap items (overlap collect/learn
~1.4×, safe batch ~10–13%) dwarf anything in the possession code.

## Round 2: faster + more accurate (2026-11-18, `bench/ttp_bench.cpp`)

New benchmark `bench/ttp_bench.cpp` (build `bench\build_ttp_bench.bat`, run `out\ttp_bench.exe [GOAHER]`,
`TTP_SEED=n` for other scenario sets, `TTP_DUMP=1` for per-case rows) compares the frozen previous
estimator (`bench/legacy/TimeToPos_v0.h`, namespace `RLGC_v0`) against the current
`sim/rewards/TimeToPos.h` on identical scenarios graded against real RocketSim rollouts.
Static-target truth = best of several scripted policies (dodge / no dodge, boost-while-turning
variants, brake-away, brake-to-tighten-turn), so estimators are graded on "best achievable time".
Raw outputs for three seeds are in `bench/results/`.

Changes (all in `TimeToPos.h`, plus `TimeToBall` now calls the shared `timeToBallScan`):
1. **Off-facing ground model**: tick-level greedy-steering pursuit (yaw rate = v*k(v)*0.92,
   boosts while turning, brakes when the target is inside the turn circle or the car drives
   away; hands the straight remainder to `timeToPos`). Replaces the rotTime/cos(angle) model,
   which let a fast car "arrive" at a target it cannot turn onto (0.4s predicted, ~3s real).
2. **Dynamic dodging**: the drive model dodges whenever `ShouldFlip` holds (incl. crossing 1410
   mid-run, chained flips) instead of deciding once at t=0. Dodge constants re-fit from rollouts:
   air time 1.15s, net speed cost 155 uu/s (was 1.5s and x0.85, which double-counted).
3. **Aerial route keeps an airborne car's sideways velocity** (it drifted off-line for free
   before, claiming touches ~0.5s away that were >700uu off-line).
4. **Speed**: 60 Hz drive/aerial integration steps, 30 Hz turn pursuit, unrolled curvature
   table, sound "cannot cover remaining distance by maxTime" aerial early-out.

Results (mean |error| in seconds vs rollouts, ns per call; seed 1337, held-out seeds 7 / 2024 agree):

| suite | v0 error | v1 error | v0 ns | v1 ns |
|---|---|---|---|---|
| G ground, facing (160) | 0.054 (p95 0.33, max 0.88) | 0.026 (p95 0.10, max 0.13) | 646 | 312 |
| O ground, off-facing (160) | 0.244 (p95 0.72, max 1.17) | 0.097 (p95 0.27, max 0.52) | 1890 | 850 |
| A airborne spawn, low target (160) | 0.506 (p95 2.92) | 0.207 (p95 0.85) | 7217 | 4691 |
| H aerial heights | unchanged (truth bot reaches only ~6-11 of 120) | | 6810 | 4664 |
| E full TimeToBall scan, per car | see below | | 31.1us | 14.6us |

Seeds 7 / 2024: G 0.050/0.051 -> 0.027/0.028, O 0.268/0.249 -> 0.104/0.104, A 0.423/0.555 -> 0.212/0.316;
scan 35.0/33.0us -> 16.6/16.1us. `PossessionReward` output verified identical to the shared scan
(suite R, 80/80 states on every seed).

Caveats found while measuring:
- **End-to-end (suite E) shows no accuracy gain.** Its truth is a naive chase bot; ~230 of 520
  car-states are ones the bot never reaches although the model says reachable, so errors are
  dominated by bot weakness. Per-car error moves within noise (1.07->1.04, 1.03->0.99, 0.84->0.85)
  and agreement with the true first-toucher is 65-79%, not reliably better or worse (nominally
  -2..-4 points in two seeds, within the ~+-4 point sampling noise). Expect the possession label
  to change in ~10-13% of random 1v1 states.
- **Aerials are not improved or validated** beyond the sideways-velocity fix: the scripted aerial
  controller only reaches a small fraction of targets, so Suite H is weak evidence. Hard-landing
  tumbles (A suite max error 3-4s) are still unmodelled.
- The old `tests/time_to_pos_test.cpp` Suite 1 gets worse (0.082 -> 0.149) because its truth
  dodges once at t=0 and never mid-run, while the model now chains dodges as players do. Its
  aerial Suite 4 is unchanged (0.189) and Suite 5 improves (0.170 -> 0.093).
- Pre-existing quirk surfaced by the parity suite: the capped sweep can miss a touch the uncapped
  sweep finds when refinement lands before the previous sample (0-2 of 80 states).
- `_sim` needs a rebuild to pick up the new estimator (not done: training may hold the `.pyd`).
