# Possession / TimeToPos improvement list — ranked by impact (report only, no code changes)

**Baseline facts anchoring the estimates**
- Live run: `main.py:25` → `(sim.ZeroSumReward(sim.PossessionReward(stepInterval=2), 1, 1), 0.25)` — possession active every 2nd step, weight 0.25, zero-sum.
- The i=0 spurious-touch bug found earlier today is fixed in source but `_sim` is not rebuilt (training running).
- Estimator validated mean error 0.094s — but every test scenario spawns the car **grounded and facing the target** (confirmed: time_to_pos_test.cpp:326-331, possession_scan_test.cpp:334-343). Everything below marked "unvalidated" lives outside that coverage.
- Per-call costs (scan bench): ground-chase TimeToBall ≈ 0.5–3µs, aerial/unreachable ≈ 12–43µs. Env step ≈ 2.5ms total; no per-reward profiling exists.

---

## 1. Airborne cars: no land-then-drive fallback — ACCURACY, biggest impact
**Where:** TimeToPos.h:228 (`if (!car.airborne && ...)` gates the ground route; airborne cars get only the weak aerial glide — 66.7 uu/s² accel, boost gated on nose-up).
**Current behavior:** a car mid-dodge/fall chasing a low ball gets graze-penalty (+0.15s at closest approach) or 9999 UNREACHABLE, when the real answer is "land, then drive" ≈ 0.5–2s.
**Impact:** HIGH. Airborne states are constant in play (dodges/jumps); magnitude up to 9999-vs-~1s — flips "can't contest" to "can contest", the largest possible possession-label change, hitting both teams via the zero-sum wrap.
**Fix sketch:** two-phase estimate — ballistic descent to rest height from current vz, landing point = pos + v_xz·t_land, then `timeToPos` from there; min() with the aerial route.
**Effort:** 1–2h + airborne test suite (possession_scan_test.cpp:305 already has an unused `aerialCar` field).

## 2. Ground route rotation model: rotTime blows up for slow off-facing cars — ACCURACY
**Where:** TimeToPos.h:239-240 — `rotTime = ang / (computeTurningRate(v) + ε)`; turn rate = v·k(v) → 0 at v≈0 → rotTime ≈ 1e7s for a stationary car facing even 45° off.
**Current behavior:** boost/flips gated on `t >= rotTime` → a slow off-facing car gets no boost for the whole sim → throttle-only cruise at ~1410 → arrival overestimated ~0.7–3s (3000uu: ~2.9s vs ~1.9s boosted). Also unvalidated: during rotation the model accelerates toward the target while a real off-facing car throttles away.
**Impact:** HIGH-MEDIUM. Slow off-facing states are constant (post-50/50 stops, bumps, recoveries); seconds-level errors flip possession labels.
**Fix sketch:** distance-to-turn closed form (at low speed the car completes θ rad after ≈ θ/k(v) uu — 45° ≈ 114uu ≈ 0.4s from standstill); optionally cos(ang) factor on closing progress during rotation; new off-facing ground suite.
**Effort:** 1–2h.

## 3. Flip policy ignores boost — ACCURACY, policy change
**Where:** TimeToPos.h:47 `ShouldFlip(vel)` — flips at ≥1410 uu/s even with 100 boost.
**Current behavior:** model flips when boosted driving is far faster (991 uu/s² vs flip: +500 once, 1.5s at 66.7, ×0.85 landing) → arrival overestimated ~0.2–0.6s for boosted cars in [1410, 1800) (8000uu: ~4.3s flip vs ~3.65s boost).
**Impact:** MEDIUM-HIGH. High frequency (boosted supersonic-ish approaches are constant), moderate magnitude.
**Fix sketch:** `ShouldFlip(vel, boost)` — flip only when boost ≈ 0 (threshold ~10–15, tunable). Validation is cheap: the rollout harness already consults ShouldFlip for its flip decision (time_to_pos_test.cpp:370), so truth and model change together.
**Effort:** 30–60m.

## 4. Closed-form ground lower bound in TimeToBall — SPEED, value-identical
**Where:** CommonRewards.h:362 — ground bound `gap/2300` assumes instant supersonic; weak for slow cars → samples pass and each pay a capped timeToPos3D (~0.5–3µs wasted each).
**Fix:** optimistic cover integral (linear-ODE boost ramp from current speed, dv/dt = 2591.667 − 1.0286·v, cap 2300, boost-out at τ), invert cover(t) = gap. Strictly tighter, still a valid lower bound → pruning stays exact (scan-bench `--verify` must stay 0/3000).
**Impact:** ~10–25% off the sweep in ground-chase states; small overall (sweep is a fraction of 2.5ms, live run already halves sweeps at stepInterval=2). Zero reward-value change.
**Effort:** ~1h.

## 5. Aerial route ignores yaw facing — ACCURACY
**Where:** TimeToPos.h:321 ("yaw facing is folded into the jump delay") — fixed 10-tick ground run regardless of facing, then boost along the line.
**Current behavior:** car facing 90–180° off a high target → aerial time underestimated ~0.3–1s (real yaw time unaccounted).
**Impact:** MEDIUM. Moderate frequency; underestimates arrival ("arrives sooner than possible").
**Fix sketch:** jump at max(AERIAL_JUMP_DELAY_TICKS, yawTicks), yawTicks = ang/turnRate(v); add off-facing aerial cases to Suite 4.
**Effort:** ~1h.

## 6. Supersonic tail skips a pending flip's landing scrape — ACCURACY, narrow
**Where:** TimeToPos.h:108 early-return. Flip kick clamping to 2300 (decision speed 1717–1800, few boost) → cruises at 2300 forever, missing the ×0.85 landing scrape → ~15% underestimate of the remaining time in that band.
**Impact:** SMALL. **Effort:** ~30m.

## 7. Dead param + write-only vectors — CLEANUP, value-neutral
- `kickoffScale` stored (CommonRewards.h:435) but never read; binding default 10 (Bind.cpp:503) ≠ C++ default 0 — inconsistent, a trap if ever wired (kickoff ×10 remains deferred by design).
- `orangeTimes`/`blueTimes` are write-only scratch (no reads anywhere) — deletable.
**Impact:** none today; prevents future confusion. **Effort:** trivial.

---

**Verification approach when items get implemented later:** extend time_to_pos_test.cpp with off-facing ground / airborne-spawn / off-facing aerial suites; use possession_scan_test.cpp's unused `aerialCar` field for airborne end-to-end truth; re-run scan-bench `--verify` after #4; add a churn probe counting how many seeded states flip the minOrange<minBlue comparison per fix; rebuild `_sim` only when training is stopped (the earlier i=0 fix is still pending that rebuild too).

**Out of scope but bigger:** if iteration speed is the real goal, the speed-roadmap items (overlap collect/learn ~1.4×, safe batch ~10–13%) dwarf anything in the possession code.

**Execution for this approved plan:** save this list to `docs/possession_timetopos_improvements.md` as durable reference; no source changes.