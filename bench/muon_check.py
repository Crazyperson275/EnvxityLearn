# Muon optimizer checks (run with the Python313 exe, from the repo root):
#
#   python bench/muon_check.py
#
# 1. Newton-Schulz: both coefficient sets orthogonalize (singular values land near 1,
#    output close to the exact U V^T), batched == per-matrix
# 2. Param routing for the main.py MLP and an attention config: hidden matrices on
#    Muon, input layer / output heads / biases / LayerNorm on Adam
# 3. Update size: the RMS-matched Muon step is ~0.2 * lr * muonLRScale per element
# 4. fp16 GradScaler: an inf gradient skips that model's step, momentum untouched
# 5. Checkpoints: exact round trip, Adam save -> Muon run, config wins over saved
#    group options, toggled muonInputLayer restarts only the affected optimizer
# 6. PPO.learn() smoke step on synthetic experience
import copy
import os
import tempfile
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learn.muon import MuonAdamW, zeropowerNS  # noqa: E402
from learn.ppo import PPO, PPOConfig, loadPPO  # noqa: E402

DEV = torch.device("cuda")
OBS, ACTIONS = 167, 90
failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def mainConfig(optim="muon", **muon):
    cfg = PPOConfig()
    cfg.sharedHead.layerSizes = [1024, 1024, 1024]
    cfg.policy.layerSizes = [1024, 512]
    cfg.critic.layerSizes = [1024, 1024]
    for m in (cfg.sharedHead, cfg.policy, cfg.critic):
        m.optim = optim
    cfg.batchSize, cfg.miniBatchSize, cfg.klEvalSamples = 4096, 1024, 2048
    for k, v in muon.items():
        setattr(cfg, k, v)
    return cfg


def groupsOf(optim):
    return {g["muon"]: g["params"] for g in optim.param_groups}


def fakeGrads(ppo, seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for model in ppo.models.values():
        for p in model.parameters():
            p.grad = torch.randn(p.shape, device=DEV, generator=gen) * 1e-2


def stepAll(ppo):
    for optim in ppo.optims.values():
        optim.step()
        optim.zero_grad()


def snapshot(ppo):
    return [p.detach().clone() for m in ppo.models.values() for p in m.parameters()]


def nsChecks():
    print("1. Newton-Schulz")
    torch.manual_seed(0)
    for shape in [(1024, 1024), (512, 1024), (1024, 512), (167, 1024), (1024, 167)]:
        k = min(shape)
        U, _ = torch.linalg.qr(torch.randn(shape[0], k, device=DEV))
        V, _ = torch.linalg.qr(torch.randn(shape[1], k, device=DEV))
        # Spectrum spanning 100x, like a real momentum buffer's dominant part
        s = torch.logspace(0, -2, k, device=DEV)
        G = U @ torch.diag(s) @ V.T
        exact = U @ V.T
        # Bands from the methods' design: Keller's quintic leaves singular values roughly
        # in [0.5, 1.2] (small ones least converged), Polar Express in ~1 +- 0.15 (its
        # safety cushion + bf16). A mistyped coefficient lands far outside either
        for coeffs, lo, hi in (("keller", 0.45, 1.25), ("polar", 0.8, 1.2)):
            O = zeropowerNS(G, 5, coeffs).float()
            sv = torch.linalg.svdvals(O)
            cos = torch.nn.functional.cosine_similarity(O.flatten(), exact.flatten(), dim=0).item()
            q = torch.quantile(sv, torch.tensor([0.02, 0.98], device=DEV)).tolist()
            check(O.shape == G.shape and lo <= q[0] and q[1] <= hi and cos > 0.97,
                  f"{coeffs:6s} {shape}: singular values 2-98% [{q[0]:.3f}, {q[1]:.3f}], cos to UV^T {cos:.4f}")
    G = torch.randn(4, 512, 1024, device=DEV)
    batched = zeropowerNS(G).float()
    single = torch.stack([zeropowerNS(g).float() for g in G])
    diff = (batched - single).abs().max().item()
    check(diff < 2e-2, f"batched vs per-matrix max|diff| {diff:.2e}")


def routingChecks():
    print("2. Routing")
    ppo = PPO(OBS, ACTIONS, mainConfig(), DEV)
    sh, pol, cri = (groupsOf(ppo.optims[n]) for n in ("sharedHead", "policy", "critic"))
    check([tuple(p.shape) for p in sh[True]] == [(1024, 1024), (1024, 1024)], "sharedHead: 2 hidden matrices on Muon")
    check(any(tuple(p.shape) == (1024, OBS) for p in sh[False]), "sharedHead: input layer on Adam")
    check([tuple(p.shape) for p in pol[True]] == [(1024, 1024), (512, 1024)], "policy: hidden matrices on Muon")
    check(any(tuple(p.shape) == (ACTIONS, 512) for p in pol[False]), "policy: logit head on Adam")
    check([tuple(p.shape) for p in cri[True]] == [(1024, 1024), (1024, 1024)], "critic: hidden matrices on Muon")
    check(any(tuple(p.shape) == (1, 1024) for p in cri[False]), "critic: value head on Adam")
    check(all(p.ndim != 2 or p.shape[1] == OBS or p.shape[0] in (1, ACTIONS)
              for g in (sh, pol, cri) for p in g[False]), "Adam side holds only biases/LN + input/output weights")

    ppo = PPO(OBS, ACTIONS, mainConfig(muonInputLayer=True), DEV)
    check(any(tuple(p.shape) == (1024, OBS) for p in groupsOf(ppo.optims["sharedHead"])[True]),
          "muonInputLayer=True moves the input layer to Muon")

    cfg = mainConfig()
    cfg.attention, cfg.sharedHead.layerSizes = True, []
    query, token = 40, 25
    ppo = PPO(query + token * 5, ACTIONS, cfg, DEV, query, token)
    enc = ppo.models["policy"][0]
    muonIds = {id(p) for p in groupsOf(ppo.optims["policy"])[True]}
    check(id(enc.queryEmbed[0].weight) not in muonIds and id(enc.tokenEmbed[0].weight) not in muonIds,
          "attention: query/token embed input layers on Adam")
    check(all(id(b.keyValue.weight) in muonIds and b.keyValue.weight._muonSplit == 2 for b in enc.blocks),
          "attention: fused K|V on Muon, split in 2")
    check(id(ppo.models["policy"][-1].weight) not in muonIds, "attention: logit head on Adam")
    fakeGrads(ppo, 1)
    stepAll(ppo)
    check(all(torch.isfinite(p).all() for m in ppo.models.values() for p in m.parameters()), "attention: step is finite")

    cfg.sharedHead.layerSizes = [1024]
    ppo = PPO(query + token * 5, ACTIONS, cfg, DEV, query, token)
    enc = ppo.models["sharedHead"][0]
    muonIds = {id(p) for p in groupsOf(ppo.optims["sharedHead"])[True]}
    check(id(enc.queryEmbed[0].weight) not in muonIds and id(enc.tokenEmbed[0].weight) not in muonIds
          and id(ppo.models["sharedHead"][1].weight) in muonIds, "shared attention: embeds on Adam, shared layer on Muon")
    check(all(id(b.keyValue.weight) in muonIds and b.keyValue.weight._muonSplit == 2 for b in enc.blocks),
          "shared attention: fused K|V split in 2")
    check(id(ppo.models["policy"][0].weight) in muonIds | {id(p) for p in groupsOf(ppo.optims["policy"])[True]},
          "shared attention: first policy layer on Muon")
    obs = torch.randn(8, query + token * 5, device=DEV)
    with torch.autocast("cuda", enabled=ppo.useFP16):
        h = ppo.head(obs)
        loss = ppo.models["policy"](h).float().pow(2).mean() + ppo.models["critic"](h).float().pow(2).mean()
    ppo.scaler.scale(loss).backward()
    check(all(p.grad is not None for p in ppo.models["sharedHead"].parameters()), "shared attention: gradients reach the encoder")
    with tempfile.TemporaryDirectory() as folder:
        torch.save(ppo.state(), os.path.join(folder, "models.pt"))
        loaded = loadPPO(folder, DEV, ACTIONS, query, token)
    masks = torch.ones(8, ACTIONS, dtype=torch.bool, device=DEV)
    with torch.no_grad():
        check(torch.allclose(loaded.policyProbs(obs, masks), ppo.policyProbs(obs, masks)), "shared attention: save -> loadPPO")


def updateSizeChecks():
    print("3. Update size")
    for scale in (1.0, 2.0):
        ppo = PPO(OBS, ACTIONS, mainConfig(muonLRScale=scale), DEV)
        lr = 1e-3
        ppo.setLearningRates(lr, lr, verbose=False)
        muonParams = [p for o in ppo.optims.values() for p in groupsOf(o)[True]]
        before = [p.detach().clone() for p in muonParams]
        fakeGrads(ppo, 2)
        stepAll(ppo)
        rms = [((p - b).pow(2).mean().sqrt() / lr).item() for p, b in zip(muonParams, before)]
        target = 0.2 * scale
        check(all(0.65 * target < r < 1.15 * target for r in rms),
              f"muonLRScale={scale}: Muon update RMS / lr in [{min(rms):.3f}, {max(rms):.3f}] (target ~{target})")


def ampChecks():
    print("4. GradScaler")
    ppo = PPO(OBS, ACTIONS, mainConfig(), DEV)
    scaler = torch.amp.GradScaler("cuda")
    obs = torch.randn(256, OBS, device=DEV)

    def backward():
        with torch.autocast("cuda"):
            h = ppo.head(obs)
            loss = ppo.models["policy"](h).float().pow(2).mean() + ppo.models["critic"](h).float().pow(2).mean()
        scaler.scale(loss).backward()

    backward()
    victim = groupsOf(ppo.optims["sharedHead"])[True][0]
    victim.grad[0, 0] = float("inf")
    shBefore = [p.detach().clone() for p in ppo.models["sharedHead"].parameters()]
    polBefore = [p.detach().clone() for p in ppo.models["policy"].parameters()]
    for o in ppo.optims.values():
        scaler.unscale_(o)
    for o in ppo.optims.values():
        scaler.step(o)
        o.zero_grad()
    scaler.update()
    check(all(torch.equal(a, b) for a, b in zip(shBefore, ppo.models["sharedHead"].parameters())),
          "inf grad: sharedHead step skipped")
    check(len(ppo.optims["sharedHead"].state) == 0, "inf grad: no momentum written")
    check(not all(torch.equal(a, b) for a, b in zip(polBefore, ppo.models["policy"].parameters())),
          "inf grad: other models still stepped")
    backward()
    for o in ppo.optims.values():
        scaler.unscale_(o)
        scaler.step(o)
        o.zero_grad()
    scaler.update()
    check(not all(torch.equal(a, b) for a, b in zip(shBefore, ppo.models["sharedHead"].parameters())),
          "clean grad: sharedHead steps again")


def checkpointChecks():
    print("5. Checkpoints")
    ppo = PPO(OBS, ACTIONS, mainConfig(), DEV)
    fakeGrads(ppo, 3)
    stepAll(ppo)
    state = copy.deepcopy(ppo.state())
    other = PPO(OBS, ACTIONS, mainConfig(), DEV)
    other.loadState(copy.deepcopy(state))
    for p in (ppo, other):
        fakeGrads(p, 4)
        stepAll(p)
    check(all(torch.equal(a, b) for a, b in zip(snapshot(ppo), snapshot(other))),
          "save/load round trip: next step bit-exact")

    adam = PPO(OBS, ACTIONS, mainConfig("adam"), DEV)
    fakeGrads(adam, 5)
    stepAll(adam)
    muon = PPO(OBS, ACTIONS, mainConfig(), DEV)
    muon.loadState(copy.deepcopy(adam.state()))
    check(all(isinstance(o, MuonAdamW) and len(o.state) == 0 for o in muon.optims.values()),
          "Adam save -> Muon run: loads, optimizer state fresh")
    check(all(torch.equal(a, b) for a, b in zip(snapshot(adam), snapshot(muon))), "Adam save -> Muon run: weights loaded")

    scaled = PPO(OBS, ACTIONS, mainConfig(muonLRScale=3.0, muonMomentum=0.9), DEV)
    scaled.loadState(copy.deepcopy(state))
    g = groupsOf(scaled.optims["policy"])
    mg = next(gr for gr in scaled.optims["policy"].param_groups if gr["muon"])
    check(mg["lrScale"] == 3.0 and mg["momentum"] == 0.9 and len(scaled.optims["policy"].state) > 0,
          "config wins over saved group options, state still loaded")
    del g

    toggled = PPO(OBS, ACTIONS, mainConfig(muonInputLayer=True), DEV)
    toggled.loadState(copy.deepcopy(state))
    check(len(toggled.optims["sharedHead"].state) == 0 and len(toggled.optims["policy"].state) > 0,
          "muonInputLayer toggled: only sharedHead's optimizer restarts")
    check(any(tuple(p.shape) == (1024, OBS) for p in groupsOf(toggled.optims["sharedHead"])[True]),
          "muonInputLayer toggled: new grouping in effect")


def learnChecks():
    print("6. PPO.learn")
    ppo = PPO(OBS, ACTIONS, mainConfig(), DEV)
    n = 4096
    with torch.no_grad(), torch.autocast("cuda"):
        obs = torch.randn(n, OBS, device=DEV)
        masks = torch.ones(n, ACTIONS, dtype=torch.bool, device=DEV)
        actions, logProbs = ppo.act(obs, masks)
    exp = {"obs": obs.half(), "masks": masks, "actions": actions.long(), "logProbs": logProbs.float(),
           "advantages": torch.randn(n, device=DEV), "targetValues": torch.randn(n, device=DEV)}
    report = {}
    ppo.learn(exp, report)
    keys = ["Policy Update RMS", "Critic Update RMS", "Shared Head Update RMS", "Post-Update KL"]
    check(all(k in report and report[k] == report[k] and report[k] > 0 for k in keys),
          "learn step reports finite Update RMS / Post-Update KL: "
          + ", ".join(f"{k}={report.get(k, float('nan')):.3e}" for k in keys))
    check(report.get("Non-Finite Grad") == 0, "no non-finite grads")


if __name__ == "__main__":
    nsChecks()
    routingChecks()
    updateSizeChecks()
    ampChecks()
    checkpointChecks()
    learnChecks()
    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILED'}")
    sys.exit(1 if failures else 0)
