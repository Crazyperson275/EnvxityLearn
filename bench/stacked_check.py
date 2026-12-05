# Checks the stacked past-opponent forward for attention models (learn/stacked.py
# VmapStackedPolicy). Run with the Python313 exe from the repo root:
#   - stackSignature: same attention architecture -> same signature, other heads/sizes differ
#   - makeStackedPolicy picks VmapStackedPolicy for attention, StackedPolicy for flat
#   - each member's stacked logits match its own forward, eager and as a CUDA graph
#     (log probs of the sampled actions, the same check collect() runs)
#   - timing: one stacked forward vs one actor per version
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learn.actors import GraphedActor, StaticPolicy  # noqa: E402
from learn.models import policyProbs  # noqa: E402
from learn.ppo import PPO, PPOConfig  # noqa: E402
from learn.stacked import StackedPolicy, VmapStackedPolicy, makeStackedPolicy, stackSignature  # noqa: E402

QUERY, TOKEN, TOKENS, ACTIONS, PER = 87, 55, 7, 90, 205
OBS = QUERY + TOKENS * TOKEN
dev = torch.device("cuda")


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def model(attention=True, heads=4, sharedHead=(256,)):
    cfg = PPOConfig()
    cfg.useFP16 = True
    cfg.attention, cfg.attentionSize, cfg.attentionHeads = attention, 128, heads
    cfg.sharedHead.layerSizes = list(sharedHead)
    cfg.policy.layerSizes = [256]
    ppo = PPO(OBS, ACTIONS, cfg, dev, QUERY if attention else 0, TOKEN if attention else 0)
    with torch.no_grad():  # Distinct, non-trivial weights per member (out/ff start at zero)
        for m in ppo.models.values():
            for p in m.parameters():
                p.normal_(0, 0.05)
    return {k: v for k, v in ppo.models.items() if k != "critic"}


def version(models):
    return {"models": models}


def obs(n):
    x = torch.randn(n, OBS, device=dev)
    for i in range(n):  # 1 to 3 padded player tokens per row, like real games
        pad = 1 + i % 3
        x[i, OBS - pad * TOKEN:] = 0
    return x.half()


def main():
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        members = [model() for _ in range(3)]
        other = model(heads=8)
        flat = [model(attention=False, sharedHead=(256, 256)) for _ in range(2)]
        extra = model()

    print("Signatures")
    sigs = [stackSignature(version(m), OBS, 1, True) for m in members]
    check(sigs[0] is not None and sigs.count(sigs[0]) == 3, "same attention architecture -> one signature")
    check(stackSignature(version(other), OBS, 1, True) != sigs[0], "other numHeads -> other signature")
    check(stackSignature(version(flat[0]), OBS, 1, True)[0] != "vmap", "flat models keep the StackedPolicy signature")

    policies = [StaticPolicy(m, dev, True, 1) for m in members]
    check(isinstance(makeStackedPolicy(policies, PER), VmapStackedPolicy), "attention -> VmapStackedPolicy")
    check(isinstance(makeStackedPolicy([StaticPolicy(m, dev, True, 1) for m in flat], PER), StackedPolicy),
          "flat -> StackedPolicy")

    print("Stacked logits vs each member's own forward")
    stacked = VmapStackedPolicy(policies, PER)
    x = obs(PER * len(members))
    masks = torch.ones(len(x), ACTIONS, dtype=torch.bool, device=dev)
    with torch.no_grad(), torch.autocast("cuda"):
        got = torch.vmap(stacked.logits)(stacked.params, x.view(len(members), PER, -1)).float()
        err = 0.0
        for i, p in enumerate(policies):
            ref = policyProbs(p.models, x[i * PER:(i + 1) * PER], masks[:PER], 1).float()
            mine = torch.softmax(got[i], -1).clamp(1e-11, 1)
            err = max(err, (ref.log() - mine.log()).abs().max().item())
    check(err < 1e-2, f"eager: max |log prob err| {err:.2e}")

    actor = GraphedActor(stacked, len(x), OBS, ACTIONS)
    acts, logProbs = actor(x.cpu().numpy(), masks.cpu().numpy())
    err = 0.0
    with torch.no_grad(), torch.autocast("cuda"):
        for i, p in enumerate(policies):
            rows = slice(i * PER, (i + 1) * PER)
            probs = policyProbs(p.models, x[rows], masks[rows], 1).float()
            ref = probs.log().gather(-1, torch.from_numpy(acts[rows]).long().to(dev)[:, None]).flatten().cpu()
            err = max(err, (ref - torch.from_numpy(logProbs[rows])).abs().max().item())
    check(err < 0.05, f"CUDA graph: sampled actions' log probs match each member (max err {err:.2e})")

    print("Timing (4 members x 205 players)")
    members4 = policies + [StaticPolicy(extra, dev, True, 1)]
    x4, m4 = obs(PER * 4).cpu().numpy(), masks[:1].expand(PER * 4, -1).cpu().numpy()
    one = GraphedActor(VmapStackedPolicy(members4, PER), PER * 4, OBS, ACTIONS)
    each = [GraphedActor(p, PER, OBS, ACTIONS) for p in members4]

    def t(f, k=100):
        for _ in range(5):
            f()
        s = time.perf_counter()
        for _ in range(k):
            f()
        return (time.perf_counter() - s) / k * 1e3
    stackedMs = t(lambda: one(x4, m4))
    eachMs = t(lambda: [a(x4[i * PER:(i + 1) * PER], m4[:PER]) for i, a in enumerate(each)])
    print(f"  stacked {stackedMs:.2f} ms vs one actor per version {eachMs:.2f} ms")


if __name__ == "__main__":
    main()
