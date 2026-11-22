import math

import torch
from torch import nn

# Muon (https://kellerjordan.github.io/posts/muon/): SGD-momentum whose update for each
# hidden weight matrix is replaced by its nearest semi-orthogonal matrix (all singular
# values ~1), computed with a few Newton-Schulz iterations. The update's size is then
# set by the LR alone, independent of the gradient's spectrum, so weak-but-consistent
# directions move as fast as dominant ones.
#
# MuonAdamW holds both halves of one model: Muon groups for the hidden 2D matrices and
# Adam groups for everything Muon shouldn't touch (input layer, output heads, biases,
# LayerNorm gains). One optimizer per model keeps PPO's GradScaler unscale/step cycle,
# zero_grad, checkpoints and setLearningRates working unchanged.
#
# LR: the Muon update is scaled by 0.2 * sqrt(max(A, B)) (Moonlight, arXiv 2502.16982),
# which gives it the per-element RMS of a typical AdamW update (~0.2 * lr), so the Adam
# LR carries over. group["lrScale"] multiplies on top (PPOConfig.muonLRScale for Muon
# groups, 1 for Adam groups); group["lr"] is the base LR that setLearningRates, the
# decay schedule and the KL controller drive

# Keller Jordan's quintic, same constants as torch.optim.Muon
KELLER_COEFFS = [(3.4445, -4.7750, 2.0315)]
# Polar Express (arXiv 2505.16932), per-iteration coefficients for 5 iterations as used
# in modded-nanogpt (safety factor 2e-2, cushion 2). Converges closer to exactly 1
POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]
NS_COEFFS = {"keller": KELLER_COEFFS, "polar": POLAR_COEFFS}


# Approximate orthogonalization U V^T of G = U S V^T, for one matrix (2D) or a batch of
# same-shape matrices (3D). bf16 is stable for this iteration (Keller) and runs on
# tensor cores. Iterations past the end of a coefficient table reuse its last entry
def zeropowerNS(G, steps=5, coeffs="keller"):
    table = NS_COEFFS[coeffs]
    X = G.to(torch.bfloat16)
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT  # Iterate on the smaller Gram matrix
    norm = X.norm(dim=(-2, -1), keepdim=True)
    if coeffs == "polar":
        X = X / (norm * (1 + 2e-2) + 1e-6)
    else:
        X = X / norm.clamp(min=1e-7)
    for i in range(steps):
        a, b, c = table[min(i, len(table) - 1)]
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tall:
        X = X.mT
    return X


class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4):
        defaults = {"lr": lr, "lrScale": 1.0, "weight_decay": 0.0, "muon": False,
                    "momentum": 0.95, "nesterov": True, "nsSteps": 5, "nsCoeffs": "keller",
                    "betas": (0.9, 0.999), "eps": 1e-8}
        super().__init__(params, defaults)
        for group in self.param_groups:
            if group["muon"]:
                for p in group["params"]:
                    if p.ndim != 2:
                        raise ValueError(f"Muon groups only take 2D params, got {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["muon"]:
                self._muonStep(group)
            else:
                self._adamStep(group)
        return loss

    def _muonStep(self, group):
        lr = group["lr"] * group["lrScale"]
        mu, wd = group["momentum"], group["weight_decay"]
        # Same-shape blocks are orthogonalized together in one batched NS call
        buckets = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            buf = state["momentum_buffer"]
            buf.lerp_(p.grad, 1 - mu)
            update = p.grad.lerp(buf, mu) if group["nesterov"] else buf
            # _muonSplit = k: the rows are k fused matrices (e.g. attention K and V),
            # each orthogonalized on its own
            k = getattr(p, "_muonSplit", 1)
            blocks = update.reshape(k, p.size(0) // k, p.size(1))
            buckets.setdefault(tuple(blocks.shape[1:]), []).append((p, blocks))

        for shape, items in buckets.items():
            ortho = zeropowerNS(torch.cat([b for _, b in items]), group["nsSteps"], group["nsCoeffs"])
            scale = 0.2 * math.sqrt(max(shape))
            offset = 0
            for p, blocks in items:
                n = blocks.size(0)
                o = ortho[offset:offset + n].reshape(p.shape)
                offset += n
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(o.to(p.dtype), alpha=-lr * scale)

    def _adamStep(self, group):
        params, grads, avgs, avgSqs, steps = [], [], [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            state["step"] += 1
            params.append(p)
            grads.append(p.grad)
            avgs.append(state["exp_avg"])
            avgSqs.append(state["exp_avg_sq"])
            steps.append(state["step"])
        if not params:
            return

        lr = group["lr"] * group["lrScale"]
        beta1, beta2 = group["betas"]
        torch._foreach_lerp_(avgs, grads, 1 - beta1)
        torch._foreach_mul_(avgSqs, beta2)
        torch._foreach_addcmul_(avgSqs, grads, grads, 1 - beta2)
        if group["weight_decay"]:
            torch._foreach_mul_(params, 1 - lr * group["weight_decay"])
        denom = torch._foreach_sqrt(avgSqs)
        torch._foreach_div_(denom, [math.sqrt(1 - beta2 ** s) for s in steps])
        torch._foreach_add_(denom, group["eps"])
        torch._foreach_addcdiv_(params, avgs, denom, [-lr / (1 - beta1 ** s) for s in steps])


# Splits a model's params into a Muon group (hidden 2D Linear weights) and an Adam
# group (inputLayers' and outputLayer's weights, every non-2D param). inputLayers go
# to Muon anyway when muonInputLayer is set. Returns (groups, summary)
def muonParamGroups(model, inputLayers=(), outputLayer=None, muonInputLayer=False):
    adamWeights = {id(m.weight) for m in inputLayers if not muonInputLayer}
    if outputLayer is not None:
        adamWeights.add(id(outputLayer.weight))
    hiddenWeights = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}

    muonParams, adamParams = [], []
    for p in model.parameters():
        if p.ndim == 2 and id(p) in hiddenWeights and id(p) not in adamWeights:
            muonParams.append(p)
        else:
            adamParams.append(p)
    groups = [g for g in ({"params": muonParams, "muon": True}, {"params": adamParams, "muon": False})
              if g["params"]]
    summary = (f"Muon {sum(p.numel() for p in muonParams):,} params in {len(muonParams)} matrices, "
               f"Adam {sum(p.numel() for p in adamParams):,} params in {len(adamParams)} tensors")
    return groups, summary


# Writes the configured hyperparameters into the groups. Also used after a checkpoint
# load, since Optimizer.load_state_dict restores the saved group options
def applyMuonConfig(optim, cfg):
    for group in optim.param_groups:
        if group["muon"]:
            group.update(lrScale=cfg.muonLRScale, weight_decay=cfg.muonWeightDecay,
                         momentum=cfg.muonMomentum, nesterov=cfg.muonNesterov,
                         nsSteps=cfg.muonNSSteps, nsCoeffs=cfg.muonNSCoeffs)
        else:
            group.update(lrScale=1.0, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
