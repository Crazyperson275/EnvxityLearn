# Bug fixes + low-drawback optimizations sweep (rev 4)

## Context

Full-codebase review (Python `learn/` + C++ `sim/` + the uncommitted external-opponents work): 8 bugs (B1 active now — `main.py:179 renderMode = True`), 3 optimizations, dead-reward removal, micro polish. All claims verified in code; evidence cited. **No commits** — edits layer on top of the in-flight work in logical groups you can commit separately later. Order: B1/B2/B8 first; B6/B7/M3 last and non-blocking. Your `main.py` tuning is untouched.

**Step 0 — safety net** (no commits = no revert point): before editing, snapshot the pre-edit tree — `git diff HEAD > .zcode/backups/pre-edit-<timestamp>.patch` (covers tracked staged+unstaged, incl. the renames) + copies of the untracked files (`tests/fakes.py`, `tests/test_external_opponents.py`, the new plan file) into the same backup dir.

## Group 1 — Runtime failures

**B1 — Render mode builds a 0-player opponent actor (ACTIVE)** — `learn/learner.py`, `learn/opponents.py`
`min(int(round(chance*numGames)), numGames-1)`: the bound reserves ≥1 self-play game so game 0 (render view) never hosts a past opponent — render mode's `numGames=1` makes it 0, so every chunk is empty, and `deploy()`'s `if not picked` guard misses non-empty-pick/empty-chunk → a 0-batch CUDA-graphed actor gets built (and, in small-numGames *training* configs, invoked every pass).
- Render block (`learner.py:255-258`, verified sequential before the :290 re-enable in `__init__`): also `cfg.pastOpponentChance = 0`, `cfg.externalOpponents = []` → :290's re-enable can't fire (its other clause `skillTracker.enabled` is also False), the manager is never constructed (:382), `PolicyVersions` never loads.
- `deploy()` (`opponents.py:~213`): `continue` on empty-`playerIdx` chunks. Covers invocation too — `collect()` calls group actors only via `for group in self.opponents.groups` (`learner.py:433-439`), and empty chunks no longer produce groups.
- Startup warning in `PastOpponentManager.__init__` when `chance > 0` but `numPastGames == 0` (non-render configs).
- Committed test (fakes): empty-`gameIdx`-with-non-empty-pool (→ `groups == []`, `makeActorFor` spy not called) **and** empty-pool (`refresh()` early-return, groups stay empty).

**B2 — `pinUpload` crashes CPU-device runs** — `learn/learner.py:621-622`
Extract the nested closure to module-level `pinUpload(arr, dev)`; pin only when `dev.type == "cuda"` (mirrors the `copyStream`/`pinExp` guards). Committed test: monkeypatch `torch.Tensor.pin_memory` to raise → CPU device call succeeds with correct values. Verification also includes a **throwaway CPU end-to-end run** (tiny cfg: 2 games, small nets, `device="cpu"`, 2-3 full iterations through collect/takeEpisodes/consume) to surface any *other* unguarded CUDA-only call in the consume path.

**B8 — `load()`: corrupt `models.pt` crashes; all-corrupt leaves stale weights + silent fall-through** — `learn/learner.py:1039-1073`
Restructure to **read both files fully before touching `ppo`** (no snapshot/restore needed; "starting new model" becomes true):
```python
try:
    state = torch.load(models_pt, map_location="cpu", weights_only=False)  # own trusted checkpoints written by save()
except torch.cuda.OutOfMemoryError: raise            # transient — never quarantine
except (pickle.UnpicklingError, RuntimeError, EOFError, zipfile.BadZipFile) as e:  # corruption signatures only
    print(f" > models.pt unreadable ({type(e).__name__}: {e}), quarantining")  # type+message logged for diagnosis
    quarantine + continue
# stats.json read (unchanged) → then, only when BOTH are good:
self.ppo.loadState(state)
# and only after loadState returns: totalTimesteps/totalIterations/runId, returnStat,
# skillRatings, entropy/kl controller state — a late failure (config mismatch) leaves the learner fully fresh
```
- `RuntimeError` stays in the catch list (torch's corrupt-zip signature) — the try wraps only `torch.load`, and **every quarantine logs the exception type and message**, so a mistakenly quarantined checkpoint (e.g. an unforeseen non-corruption RuntimeError) is immediately diagnosable; quarantine renames rather than deletes, so it's recoverable either way.
- **`weights_only=False` is deliberate**: torch 2.15.0+cu132 is installed → `weights_only=True` is the live default. Current saves are compatible (real `ppo.state()` round-trips through `torch.load` in `test_external_opponents.py:92-102` on this torch), but any future non-allowlisted object in `state()` would otherwise trip `UnpicklingError` and quarantine valid checkpoints. The explicit flag pins behavior across torch versions; the catch list then means corruption only.
- `map_location="cpu"`: deserialization can't hit device-OOM inside the catch; `load_state_dict` copies to the model's device. `OSError`/`PermissionError` deliberately uncaught (locked/transient I/O propagates, no renaming good files).
- After the loop: `print(" > No loadable checkpoint found, starting new model.")`.
- Committed tests — **real tiny PPO on CPU for all cases, no stubs** (learner via `Learner.__new__` + minimal attrs, tmpdir): (1) truncated `models.pt` newest + valid older (written via real `PPO.state()`/`torch.save`) → newest quarantined (rename asserted), older loads, `loadedCheckpoint` True; (2) all corrupt → both quarantined, `loadState` never called, `loadedCheckpoint` False, message printed; (3) `loadState` config-mismatch raises → propagates, folder not quarantined; (4) known-good single checkpoint through the real save shape → loads cleanly via the new path (guards weights_only/content compatibility).

## Group 2 — Remaining fixes

**B3 — Resume vs `policyTemperature`** — `learn/ppo.py:400-412`
Grep-verified static config (no runtime mutation anywhere) → **config wins**: warn on mismatch ("checkpoint trained at X, using config Y"), keep cfg value. `loadPPO` (:478) keeps restoring — foreign models' saves are the source of truth. (Ordering verified anyway: load :313 precedes every actor site :377/:758/distill:268.) Committed test: real tiny PPO, save at temp=2, cfg=1, `loadState` → cfg stays 1 + warning captured.

**B4 — GAE truncation bootstrap zeroed when `returnStd == 0`** — `sim/GAE.cpp:53`
Fix to `trunc ? (returnStd != 0 ? truncValues[step] * returnStd : truncValues[step]) : prevRet`; correct the :51-52 comment. Learner always passes ≥1 → shipped training unchanged; direct `sim.gae` with 0 now matches documented intent. Committed test (`tests/test_gae.py`): hand-computed expectations for `returnStd` 0/1/2 over a truncation row + terminal-last-row sanity.

**B6 — Uninitialized `ballTouchedStep`/`ballTouchedTick`** — `sim/state/Player.h:25-26` — verified `bool`; in-class `= false` (both branches of `Player.cpp:19-22` assign them; only the post-reset window is exposed).

**B7 — `boostPadIndexMap` DCL race** — `sim/state/GameState.cpp:7-9, 81-89`
Verified the map's only readers are `:97-98`, immediately after the DCL block inside `UpdateFromArena`; only writer is the builder. Replace the block with a function-local magic static (`static const bool built = _BuildBoostPadIndexMap(arena);`, builder returns `bool`) — C++11 §[stmt.dcl] one-time thread-safe init; concurrent callers block. **The flag (:8) and mutex (:9) are deleted outright — any stale reference fails to compile**, so every access provably passes through the guarded declaration. No TSAN here: correctness rests on the language guarantee + full test suite, stated as the evidence ceiling.

**M1 — Entropy normalizer 0/0** — `learn/ppo.py:335`: `.clamp(min=2)` before `.log()` — no-op for real masks, mathematically correct 0 for deterministic rows.

**M2 — Critic Loss metric weighting** — `learn/ppo.py:355`: drop `* sizeRatio` from the reported sum only (verified: accumulator detached and separate from the backward tensor, :346-347 vs :349-355). Logged curve discontinues vs previous runs — noted.

**M4 — `players[0]` OOB when `playersPerTeam == 0`** — `sim/EnvSet.cpp:145`: clean error.

## Group 3 — Optimizations

**O1 — `distillLearn` recomputes frozen teacher targets every epoch** — `learn/distill.py:130-179`
Verified read-only on `obs`/`masks` — no augmentation/noise, so targets are per-row constants. Precompute once per phase in fixed `miniBatchSize` chunks (incl. `adapter.projectTorch`), stored **fp32** (fp16 outputs upcast losslessly; ~360MB at 1M×90 + 4MB values). Per-epoch minibatches index by the existing `randperm` (RNG stream unchanged). Claim: **equivalent within tolerance** (per-row fp-level drift from batch composition — today's epochs already disagree with each other identically).
- VRAM guard: CUDA → `torch.cuda.mem_get_info()` free bytes vs probs size (×2 headroom); CPU → fixed cap. Over budget → the kept per-epoch path with a printed note.
- Speedup **measured, not estimated** (fixed short phase, before/after timing reported).
- Committed tests: (a) losses `allclose` vs an inline reference implementation (fixed seed, tiny CPU PPO+teacher); (b) **batch-composition invariance** — teacher outputs for the same rows via full-batch vs shuffled-minibatch forwards are `allclose`; (c) **fallback path** — monkeypatch `mem_get_info` to report low free → per-epoch path taken, losses still `allclose`.

**O2 — `runSkillMatches` pays `getStats()` every pass** — `learn/versions.py:158-167`
Gate-only change: `if np.any(envSet.terminals == 1): stats = envSet.getStats()` and **keep iterating `stats["goalScored"]` inside** (the proven `recordOutcomes` pattern, `opponents.py:296-301`). `getStats` verified pure (Bind.cpp:65-127). The superset proof (`goalScored ⇒ terminals == 1`) requires `GoalScoreCondition` configured — skill envs are built from the user's `makeEnv` (`versions.py:60-66`). Startup check at skill-env construction: flat `isinstance` scan of `env.terminals`, **hard raise** with a clear message if absent — verified sound: the exposed API has exactly two terminal conditions (`NoTouchCondition`, `GoalScoreCondition`, Bind.cpp:481-482), no combinator/wrapper exists in `sim/terminals/` or the bindings, `TerminalCondition` has no Python trampoline for subclassing, and `main.py` builds a flat list — wrapping is not constructible from this API. Code comment notes the check must grow if a combinator condition is ever added.

**O3 — `AttentionObs` ball-token pad allocates per call** — `sim/obs/AttentionObs.cpp:29`: `obs += FList(12 + 5)` → `obs.insert(obs.end(), 12 + 5, 0.f)` (identical output, no temp vector; matches the file's `padScratch` convention).

## Group 4 — Dead-reward removal (B5, per your earlier decision)

Grep evidence: `cd` private to `AirTouchReward`, never read (CommonRewards.h:487/491-493/500 writes only; `GetReward` :496-516 doesn't touch it; no subclasses). `kickoffScale` never read; sole caller `main.py:25` uses the `stepInterval` kwarg, so `init<float,int>` → `init<int>` breaks nothing in-repo.
- `AirTouchReward`: delete `cd`, ctor init, the `PreStep` override (base `Reward.h:15` no-op; `RewardWrapper` forwards harmlessly), the `cd[t] = 1.f` write.
- `PossessionReward`: delete `kickoffScale` member (:293), ctor param (:394), binding arg (Bind.cpp:515) — the three-way inconsistent defaults die with it.
No deprecation shim: zero callers exist to deprecate for.

## Group 5 — Whitespace only

**M3** — re-indent `sim/EnvSet.cpp:102-131` to actual scope (verified brace-balanced); separable/droppable.

## Out of scope

Your `main.py` tuning; `DefaultObs`/`DefaultObsPadded` allocations; `ZeroSumReward::_lastRewards` copy guard; `paramVec` metric copies; `loadPPO`'s own `torch.load` (default-True behavior validated by its passing round-trip tests).

## Files touched

`learn/learner.py`, `learn/opponents.py`, `learn/ppo.py`, `learn/distill.py`, `learn/versions.py`; `sim/GAE.cpp`, `sim/rewards/CommonRewards.h`, `sim/Bind.cpp`, `sim/state/Player.h`, `sim/state/GameState.cpp`, `sim/obs/AttentionObs.cpp`, `sim/EnvSet.cpp`; new tests: `tests/test_load_fallback.py`, `tests/test_gae.py`, `tests/test_learner_misc.py` (pinUpload + temperature), `tests/test_distill_learn.py`, B1 cases alongside the existing fakes tests.

## Verification

1. **Build**: rebuild `_sim` (vcvars.bat + x64-RelWithDebInfo).
2. **Committed tests** (Python313): existing 3 suites + 4 new files — B2/B3/B4/B8 regression-covered.
3. **Throwaway CPU run**: tiny config, `device="cpu"`, 2-3 full iterations — exercises the whole consume path for unguarded CUDA-only calls.
4. **Render mode**: run `main.py` briefly — no `PolicyVersions` load, no `PastOpponents:` line, rendering starts.
5. **O1**: unit tests (allclose, invariance, fallback) + measured Distill Learn Time delta on a fixed short phase, reported in the wrap-up.
6. **B7**: no TSAN — magic-static guarantee + full-suite pass stated as the evidence ceiling.