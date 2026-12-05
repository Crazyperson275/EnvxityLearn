# Consumption-phase equivalence + speed harness (run with the Python313 exe, from the repo root).
#
# Builds one synthetic iteration shaped like main.py's (1M rows, 2v2 AdvancedObs = 167,
# 90 actions, 25k minibatches, 1 epoch, fp16, teacher pull through the 1v1 obs adapter),
# then runs the real Learner.consume() on it from a fixed model/optimizer/rng state.
#
#   python bench/consume_equiv.py --save out/consume_base.pt   # record a reference
#   python bench/consume_equiv.py --compare out/consume_base.pt
#
# Each invocation runs consume() `--runs` times from the same state; run 0 vs run 1 is
# the noise floor of the current code, and --compare checks run 0 against the saved
# reference: post-step parameters (max abs diff, delta cosine similarity) and every
# report metric. Timing lines are the medians over the runs (after a warmup run).
import argparse
import copy
import math
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sim  # noqa: E402
from learn.distill import TeacherPull, loadTeacher, makeObsAdapter  # noqa: E402
from learn.learner import Learner, LearnerConfig, WelfordStat  # noqa: E402
from learn.metrics import Report  # noqa: E402
from learn.ppo import PPO  # noqa: E402

OBS, ACTIONS, PLAYERS_PER_GAME = 167, 90, 4
TEACHER = "out/build/x64-RelWithDebInfo/test"
STUDENT = "out/build/x64-RelWithDebInfo/other models/2s 6b"  # realistic trained weights


def makeConfig(rows):
    cfg = LearnerConfig()
    cfg.ppo.timestepsPerIteration = cfg.ppo.batchSize = rows
    cfg.ppo.miniBatchSize = 25_000
    cfg.ppo.epochs = 1
    cfg.ppo.entropyScale = 0.035
    cfg.ppo.gaeGamma, cfg.ppo.gammaEnd, cfg.ppo.gammaSteps = 0.99, 0.997, 10_000_000_000
    cfg.ppo.policyLR, cfg.ppo.criticLR = 1e-4, 2e-4
    cfg.ppo.sharedHead.layerSizes = [1024, 1024, 1024]
    cfg.ppo.policy.layerSizes = [1024, 512]
    cfg.ppo.critic.layerSizes = [1024, 1024]
    cfg.ppo.useFP16 = True
    cfg.transferPullWeight, cfg.transferPullEndWeight, cfg.transferPullSteps = 0.1, 0, 7_000_000_000
    return cfg


def makeExperience(ppo, rows, seed):
    rng = np.random.default_rng(seed)
    dev = ppo.device
    # Obs: trained weights + roughly normalized features. Masks: a few disabled actions per row
    obs = rng.standard_normal((rows, OBS), dtype=np.float32) * 0.5
    masks = (rng.random((rows, ACTIONS)) > 0.1).astype(np.uint8)
    masks[:, 0] = 1
    actions = np.empty(rows, np.int32)
    logProbs = np.empty(rows, np.float32)
    gen = torch.Generator(device=dev).manual_seed(seed)
    with torch.no_grad(), torch.autocast("cuda", enabled=ppo.useFP16):
        for i in range(0, rows, 50_000):
            o = torch.from_numpy(obs[i:i + 50_000]).to(dev)
            m = torch.from_numpy(masks[i:i + 50_000]).to(dev).bool()
            probs = ppo.policyProbs(o, m).float()
            a = torch.multinomial(probs, 1, True, generator=gen)
            # Behaviour policy a bit off the current one, so ratios/clipping are non-trivial
            lp = probs.log().gather(-1, a).flatten() + torch.randn(len(a), device=dev, generator=gen) * 0.05
            actions[i:i + len(a)] = a.flatten().int().cpu().numpy()
            logProbs[i:i + len(a)] = lp.cpu().numpy()
    terminals = np.zeros(rows, np.int8)
    ends = rng.random(rows) < 1 / 300
    terminals[ends] = np.where(rng.random(ends.sum()) < 0.3, 2, 1)
    terminals[-1] = 2
    rewards = (rng.standard_normal(rows) * 0.02).astype(np.float32)
    rewards[terminals == 1] += rng.choice([-1, 1], (terminals == 1).sum()).astype(np.float32)
    truncRows = np.flatnonzero(terminals == 2)
    truncNextObs = rng.standard_normal((len(truncRows), OBS), dtype=np.float32) * 0.5

    def pinned(arr):
        return torch.from_numpy(arr).pin_memory()
    # Stored like Learner.takeEpisodes() does (fp16 obs under fp16 autocast, see Learner.obsHalf)
    return {"obs": pinned(obs.astype(np.float16) if ppo.useFP16 else obs), "masks": pinned(masks), "actions": pinned(actions), "logProbs": pinned(logProbs),
            "rewards": rewards, "terminals": terminals, "truncNextObs": truncNextObs, "truncRows": truncRows}


def makeStub(cfg, ppo, teacherPull):
    # consume() only touches these attributes, so the env/collect machinery can be skipped
    stub = Learner.__new__(Learner)
    stub.cfg, stub.device, stub.ppo = cfg, ppo.device, ppo
    stub.copyStream = torch.cuda.Stream()
    stub.exploiter = None
    stub.teacherPull, stub.pullAnchor = teacherPull, 0
    stub.totalTimesteps = 2_000_000_000
    stub.overlapped = False  # Sequential consume (no PhaseTimer throttling)
    return stub


def runOnce(stub, state, exp, seed):
    ppo = stub.ppo
    ppo.loadState(copy.deepcopy(state["ppo"]))
    ppo.applyLRDecay(stub.totalTimesteps)
    stub.returnStat = WelfordStat()
    vars(stub.returnStat).update(state["returnStat"])
    stub.rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    report = Report()
    start = time.perf_counter()
    stub.consume(exp, report)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    params = torch.cat([p.detach().float().flatten() for m in ppo.models.values() for p in m.parameters()]).cpu()
    metrics = {k: float(v) for k, v in report.data.items()}
    return params, metrics, wall


TIMING_PREFIXES = ("Timing/", "GAE Time", "PPO Learn Time", "Consumption Time")


def compare(nameA, a, nameB, b, before):
    pa, ma = a
    pb, mb = b
    da, db = (pa - before).double(), (pb - before).double()
    cos = float(torch.nn.functional.cosine_similarity(da, db, dim=0))
    rel = float((da - db).norm() / da.norm().clamp_min(1e-30))
    print(f"  {nameA} vs {nameB}: params max|diff|={float((pa - pb).abs().max()):.3e}  "
          f"bit-exact={torch.equal(pa, pb)}  update cos={cos:.6f}  update rel err={rel:.3e}")
    worst = []
    for k in sorted(set(ma) & set(mb)):
        if k.startswith(TIMING_PREFIXES) or "Steps/Second" in k:
            continue
        x, y = ma[k], mb[k]
        r = abs(x - y) / max(abs(x), abs(y), 1e-12)
        worst.append((r, k, x, y))
    worst.sort(reverse=True)
    for r, k, x, y in worst[:6]:
        print(f"    {k:34s} {x: .6e} {y: .6e}  rel {r:.2e}")
    return cos, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--save")
    ap.add_argument("--compare")
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="yardstick: full fp32 (useFP16 = False)")
    ap.add_argument("--stock-ln", action="store_true", help="baseline: autocast's fp32 LayerNorm (pre-HalfLayerNorm numerics)")
    ap.add_argument("--optim", choices=["adam", "muon"], default="adam", help="optimizer for all three models")
    args = ap.parse_args()
    if args.stock_ln:
        import learn.ppo
        learn.ppo.HalfLayerNorm.forward = torch.nn.LayerNorm.forward

    dev = torch.device("cuda")
    cfg = makeConfig(args.rows)
    cfg.ppo.useFP16 = not args.fp32
    for modelCfg in (cfg.ppo.sharedHead, cfg.ppo.policy, cfg.ppo.critic):
        modelCfg.optim = args.optim
    ppo = PPO(OBS, ACTIONS, cfg.ppo, dev)
    saved = torch.load(os.path.join(STUDENT, "models.pt"), map_location=dev, weights_only=False)
    for name, model in ppo.models.items():
        model.load_state_dict(saved["models"][name])

    teacherPull = None
    if not args.no_teacher:
        teacher, _ = loadTeacher(TEACHER, ACTIONS, dev)
        adapter = makeObsAdapter(OBS, PLAYERS_PER_GAME, teacher.obsSize, context="Teacher pull")
        teacherPull = TeacherPull(teacher, adapter, cfg.transferPullValueWeight)

    exp = makeExperience(ppo, args.rows, args.seed)
    stub = makeStub(cfg, ppo, teacherPull)
    ref = torch.load(args.compare, weights_only=False) if args.compare else None
    if ref is not None:
        # Start from the reference's exact state and behaviour data: the warmup step and
        # the action sampling both run model code, which is what's being changed
        assert ref["rows"] == args.rows and ref["seed"] == args.seed, "reference was made with other --rows/--seed"
        exp["actions"].copy_(ref["actions"])
        exp["logProbs"].copy_(ref["logProbs"])
        startPPO = copy.deepcopy(ref["startPPO"])
        if args.fp32:
            startPPO.pop("scaler", None)
    else:
        # Warm the optimizer state with one step so Adam moments are realistic, then freeze it
        runOnce(stub, {"ppo": ppo.state(), "returnStat": {"mean": 0.0, "var": 0.0, "count": 0}}, exp, args.seed + 1)
        startPPO = copy.deepcopy(ppo.state())
    state = {"ppo": startPPO, "returnStat": {"mean": 0.0, "var": 50.0 * 0.04, "count": 51}}
    ppo.loadState(copy.deepcopy(startPPO))
    before = torch.cat([p.detach().float().flatten() for m in ppo.models.values() for p in m.parameters()]).cpu()

    runOnce(stub, state, exp, args.seed)  # warmup (allocator, cuBLAS heuristics)
    torch.cuda.reset_peak_memory_stats()
    results = [runOnce(stub, state, exp, args.seed) for _ in range(args.runs)]
    peak = torch.cuda.max_memory_allocated() / 2**30

    print(f"\nrows={args.rows} runs={args.runs} teacher={'on' if teacherPull else 'off'} optim={args.optim}  peak VRAM {peak:.2f} GiB")
    print("Timing (median s):")
    print(f"  {'wall consume()':28s} {statistics.median(r[2] for r in results):.4f}")
    keys = sorted(k for k in results[0][1] if k.startswith(TIMING_PREFIXES))
    for k in keys:
        print(f"  {k:28s} {statistics.median(r[1][k] for r in results):.4f}")

    print("Noise floor (same code, same seed):")
    compare("run0", results[0][:2], "run1", results[1][:2], before)
    # Yardstick: only the minibatch shuffle differs - the variation every run already has
    shuffled = runOnce(stub, state, exp, args.seed + 999)
    print("Yardstick (same code, different minibatch shuffle):")
    compare("run0", results[0][:2], "shuffle", shuffled[:2], before)

    if args.save:
        torch.save({"before": before, "params": results[0][0], "metrics": results[0][1],
                    "rows": args.rows, "seed": args.seed, "teacher": teacherPull is not None,
                    "startPPO": state["ppo"], "actions": exp["actions"].clone(),
                    "logProbs": exp["logProbs"].clone()}, args.save)
        print(f"Saved reference to {args.save}")
    if args.compare:
        assert torch.equal(ref["before"], before), "starting weights differ from the reference's"
        print("Against reference:")
        cos, rel = compare("ref", (ref["params"], ref["metrics"]), "now", results[0][:2], before)
        refWall = ref["metrics"].get("Consumption Time")
        if refWall:
            print(f"  Consumption Time: ref {refWall:.4f}s  now {results[0][1]['Consumption Time']:.4f}s")
        print("  PASS" if cos > 0.999 else "  FAIL (update direction diverged)")


if __name__ == "__main__":
    main()
