# Aerial TimeToPos: test plan, findings, and improvements

Date: 2026-11-18. Scope: the aerial route of `timeToPos3D` in `sim/rewards/TimeToPos.h`
(grounded car jumping to a high target, and airborne cars chasing a target in the air).

## Why the old aerial suite (H) could not grade the estimator

Before this work, `out\ttp_bench.exe H` graded only **7 of 120** scenarios: the scripted
"truth" car reached almost nothing, even easy targets (1800uu away, 683uu up, 100 boost).
The causes are bench bugs, not physics:

1. **Pitch lock after SetState.** RocketSim zeroes pitch torque while
   `flipTime < PITCHLOCK_EXTRA_TIME (0.3s)` (`RocketSim/src/sim/car/base.rs`, air control).
   `SetState` leaves `flipTime = 0`, so every rollout started with dead pitch for 0.3s of
   sim time. In real play `flipTime` is large (it keeps counting on the ground) unless the
   car just dodged. Confirmed with the new `C` probe: pitch=+1 gives 0 rad/s at
   flipTime=0 and 1.25 rad/s after 0.1s at flipTime=10.
2. **Double jump never fired.** Jump is edge-triggered
   (`jump_pressed = jump && !prev.jump`); the harness held jump through the last
   sustain tick and pressed again the next tick without a release.
3. **Weak controller.** Pitch-only P control toward the target line, no damping,
   no gravity compensation, no arrival-time targeting, so it overshot or flew flat.

The estimator's pitch model (`AERIAL_ORIENT_DELAY = 0.25`, `PITCH_ALIGN_ACCEL = 9.1`,
`PITCH_ALIGN_DAMP = 1.92`) was fitted against that broken truth. Actual constants
(`consts.rs` air_control, scale 2π/65536·1000 = 0.09587): pitch 12.46 rad/s², yaw 9.11,
roll 38.3; damping (pitch 2.88, yaw 1.92) scales by (1 − |input|), so it is off while the
input is saturated; max angular speed 5.5 rad/s.

## Test plan (suite X: aerial truth, replaces H as the aerial benchmark)

**Truth = best arrival over a family of strong, realistic aerial policies run in real
RocketSim**, so the estimator is graded against "near-optimal achievable time":

- State setup: `flipTime = 10` (no artificial pitch lock), pads off, ball parked far away.
  Airborne spawns get `hasJumped = true` and a fresh `airTimeSinceJump`, so a double jump
  is available exactly when the estimator's `canDoubleJump` says so.
- Ground phase: steer at the target, boost once facing, jump after a searched delay `tj`.
- Jump: hold up to the 24-tick maximum, release one tick, then double jump with zero
  pitch/yaw/roll (any stick input past the dodge deadzone would turn it into a dodge).
  `dj` ∈ {on, off} is searched.
- Air phase: arrival-time targeted aerial (the RLUtilities-style controller) for a
  searched arrival time T: required accel
  `a = 2·(target − pos − vel·tgo + ½·650·tgo²·ẑ) / tgo²`; the nose is driven to `â` with a
  3-axis PD controller (pitch/yaw PD on angular error and measured local angular
  velocity, roll keeps the car upright); boost when aligned and |a| warrants it, throttle on.
- Search: T in coarse steps from a lower bound up to the 6s horizon, then refined; every
  (tj, dj) variant; rollouts stop as soon as they can't beat the best time found.
  Truth = earliest time the car center comes within REACH = 150 of the target.
- Scenario mix (all inside a safe box so walls/ceiling don't interfere), reported per
  category so regressions are visible:
  - `Gf` grounded, facing: dist 300–4500, height 250–1700, speed −500…2200, boost 0–100
  - `Go` grounded, off-facing (45–180° yaw error)
  - `Af` airborne (mid-jump/falling: z 100–900, vz −600…600, random nose pitch ±60°,
    with and without double jump)
- Metrics per category: mean |e|, signed bias, p50/p95/max, reachability confusion
  (`miss` = estimator says unreachable but truth reached; `over` = estimator reached
  but truth did not), and ns/call for both uncapped calls and **capped** calls
  (maxTime = truth + 0.1, like the TimeToBall scan, which passes the sample time).
- Truth is cached to `out/ttp_cache_X_<seed>.bin`, so estimator iterations re-run in
  seconds (delete the file after changing the harness). Other seeds via `TTP_SEED`.
- Suite E/R remain the end-to-end and wiring checks; G/O/A guard the ground routes.

## Improvement loop

1. Baseline the current estimator on X (and E).
2. Use per-case dumps (`TTP_DUMP=1`) and traces to classify errors (orientation,
   jump/double-jump timing, boost gating, airborne initial nose, lateral drift,
   reachability gate).
3. Replace fitted-to-artifact constants with physical ones, model what the truth
   policy actually does, then re-tune the few remaining free constants against X.
4. Speed: coarser integration where accuracy allows, cheaper trig, early exits; verify
   the scan's pruning stays sound (suite R identical, E unchanged or better).

## What the harness work found (beyond the plan)

- **Jump profile probe was wrong at first:** the probe car sat at (0,0), under the ball's
  default spawn, and jumped into it. Away from the ball: J(s) = 283.5 s + 705 s^2 while
  held (0.2s), then +564.5 uu/s; the double jump adds the full 291.7 uu/s. Speed and
  throttle don't change it; settled vs freshly spawned cars jump the same.
- **Air rotation** (probe Q, PD controller from rest): time until the nose is within 23 deg
  (boost alignment) of a direction θ rad away fits 0.42·sqrt(θ − 0.40) for pitch/mixed
  axes (30–120 deg within ~0.02s).
- **Dead boost pads re-arm:** RocketSim turns a pad cooldown into "picked up now", so pads
  come back after their normal 4s/10s cooldown. All rollouts (G/O/A/E/X) now re-kill pads
  every 3s; ground suites G/O were unaffected, A/E truths shifted slightly.
- **Truth policy family had to grow** until the model's "reachable" claims were matched:
  ground brake/coast before the jump (fast cars, nearby high targets), coasting through
  the turn (off-facing), jumping before facing (air-turn), saving boost for the air,
  and for airborne spawns a land-wheels-down-first policy (the aerial controller
  otherwise crash-lands). Truth reachability went 219 → 281 of 360 (then 401/480 with
  category 3).
- **Suite A's truth is restricted** (pure ballistic fall, then drive: no air inputs), so a
  model that boosts toward a low target in the air "loses" there while being physically
  right. X category 3 (airborne, ball on the floor) grades that case with the best of
  A's land-then-drive policies and X's aerial/land-first policies.
- **Existing ground-route bug found:** `pursuitTurnTime`'s brake-away variant latched
  braking forever (and oscillated −55↔61 uu/s around zero), so it never won;
  `groundDriveTime` paid for it on every facing-away car. Removing the call left O-suite
  accuracy bit-identical and made it ~33% faster. The latch is fixed in `pursuitLineup`
  (re-enabling the fixed variant in the ground route made O slightly worse, 0.097 →
  0.108 s, so it stays off there).
- **Pre-existing, not fixed:** the ground-route part of `arrivalLowerBound` is unsound on
  ~2% of ground samples (suite E pruning check: 24–31 per seed, identical before and
  after this work): the ground-cover bound claims "can't arrive by t" while
  `groundDriveTime` arrives earlier (turning pursuit / dodge paths beat the bound).

## New aerial model (sim/rewards/TimeToPos.h)

The 60 Hz 2-D tick simulation (nose chasing the line to the target, no gravity
compensation, pitch constants fitted to the pitch-lock artifact) is replaced by a
closed-form 3-D reachability model searched over the arrival time:

- At time s after a start state (p, v, nose, boost), the car's ballistic point is
  q(s) = p + v s − ½ g s² (+ jump profile / airborne double jump). After turning the nose
  onto the target direction (0.42·sqrt(θ − 0.4), +7 ticks of wheel contact after a
  ground jump) it burns along that line: D = 991.7·b·(w − b/2) + ½·66.7·w², b = min(w,
  fuel). Reachable at s iff |target − q(s)| ≤ D + reach.
- First reachable s: gap-driven steps (bounded by how fast the gap can close), false
  position refinement, early exit once fuel is gone and the gap opens.
- Start states: jump now (air-turn if off-facing); for grounded cars, line up on the
  ground (coasting pursuit; mid-turn jumps every 0.3s), then drive on and jump at a
  coarse-to-fine grid of jump times with three ground variants (boost, save boost, brake);
  airborne cars: no jump, double jump now, or fall → land facing the target → as grounded.
  Starts that can't beat the current best cost one gap evaluation.
- Low targets for airborne cars: in-air touches only before the ballistic touchdown
  (the model has no floor); after that, land-then-drive.
- `aerialLowerBound` (shared with `arrivalLowerBound`) clamps the aerial route, so
  TimeToBall pruning on it is exact: the suite E pruning check finds 0 unsound aerial
  samples (the old code had 1–2 per seed).

## Results (bench/results/, seeds 1337 / 2024 / 7)

Suite X, all 480 scenarios (`pre` = estimator before this work; graded = both truth and
estimate reachable; miss = estimate says unreachable but truth reached it; over = the
reverse):

| seed | version | graded | mean abs err | p50  | p95  | miss | over | ns/call | ns/capped |
|------|---------|--------|--------------|------|------|------|------|---------|-----------|
| 1337 | pre     | 196    | 0.520        | 0.312| 1.642| 205  | 0    | 3896    | 2107      |
| 1337 | v1      | 399    | 0.230        | 0.090| 0.950| 2    | 13   | 2503    | 2427      |
| 2024 | pre     | 171    | 0.578        | 0.347| 2.014| 226  | 2    | 4211    | 2341      |
| 2024 | v1      | 393    | 0.226        | 0.103| 0.902| 4    | 9    | 2534    | 2344      |
| 7    | pre     | 185    | 0.480        | 0.273| 1.543| 215  | 2    | 4165    | 2376      |
| 7    | v1      | 393    | 0.243        | 0.097| 1.133| 7    | 14   | 2636    | 2486      |

Per category (seed 1337, v1 vs pre mean abs error): grounded facing 0.087 vs 0.430
(p50 0.044), grounded off-facing 0.237 vs 0.537, airborne 0.208 (88 graded; pre graded
4), airborne + low target 0.358 vs 0.565 (and 5.6x faster).

Other suites (seed 1337): G and O accuracy identical to `pre` (O 33% faster, 592 vs 884
ns, from the dead brake-away removal); A 0.328 vs 0.211 for `pre`, which reflects A's
no-air-input truth (see above), not a regression on the fair category-3 truth; E full
TimeToBall scan 14.2 µs/car vs 14.8 µs for `pre`, possession decision agreement 73.0% vs 68.8% (seed
2024: 73.5% both, seed 7: 65.6% vs 66.9%; E's chase truth uses a weak aerial
controller, so it is not a reliable aerial grade); R production parity 80/80.

## Known limits / next steps

- Off-facing grounded cars remain the weakest category (mean ~0.2s): the coasting
  pursuit is one fixed turning policy; truth mixes coasting, braking and air-turns.
- Airborne "over" cases (~10 per seed) are mostly zero/low-boost land-and-rejump cases
  where the truth's landing is messier than the model's clean touchdown.
- The model ignores the 2300 uu/s speed cap in the air (long, fully boosted flights are
  slightly optimistic) and assumes zero initial angular velocity.
- Suite E's chase truth (`ChaseTruth`) should get the X harness's aerial controller to
  become a useful end-to-end aerial grade.
- The ground-route bound unsoundness above.
