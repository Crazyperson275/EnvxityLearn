import copy
import math
import os
import threading
from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from .muon import MuonAdamW, applyMuonConfig, muonParamGroups

actionDisabledLogit = -1e10
actionMinProb = 1e-11

# Held while a CUDA graph is captured (GraphedActor) and around empty_cache() calls.
# Captures run on both threads in overlap mode (opponent actors on the collector,
# skill-match actors on the learner); torch.cuda.graph() itself does a device sync
# + empty_cache() on entry, and freeing cached memory while another thread is
# mid-capture is unsafe, so they must never interleave
GRAPH_CAPTURE_LOCK = threading.RLock()

activations = {"relu": nn.ReLU, "leakyRelu": nn.LeakyReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "gelu": nn.GELU}
# "muon": hidden 2D matrices on Muon, the rest on Adam, see learn/muon.py
optims = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "adagrad": torch.optim.Adagrad,
          "rmsprop": torch.optim.RMSprop, "muon": MuonAdamW}


@dataclass
class ModelConfig:
    layerSizes: list = field(default_factory=lambda: [256, 256, 256])
    activation: str = "relu"
    optim: str = "adam"
    layerNorm: bool = True


@dataclass
class PPOConfig:
    timestepsPerIteration: int = 50_000
    batchSize: int = 50_000  # samples per optimizer step (the effective gradient batch)
    miniBatchSize: int = 0  # 0 = batchSize. Per-forward/backward micro-batch, grads accumulate to batchSize; lower it for VRAM

    maxEpisodeDuration: float = 300  # Seconds

    # Always pick the most likely action, good for watching, horrible for learning
    deterministic: bool = False

    policy: ModelConfig = field(default_factory=ModelConfig)
    critic: ModelConfig = field(default_factory=ModelConfig)
    sharedHead: ModelConfig = field(default_factory=lambda: ModelConfig([256]))  # Empty layerSizes = no shared head

    # Needs an attention obs builder (sim.AttentionObs() or EnvixityOBSPadded(attention=True)).
    # sharedHead.layerSizes = []: policy and critic each have their own encoder.
    # Non-empty: one encoder feeds the shared layers, which feed both
    attention: bool = False
    attentionBlocks: int = 2
    attentionHeads: int = 4
    attentionSize: int = 128

    epochs: int = 2
    policyLR: float = 3e-4
    criticLR: float = 3e-4

    # Linear LR decay to LR * lrDecayFactor between lrDecayStartSteps and
    # lrDecayStartSteps + lrDecaySteps total timesteps (held at the factor afterwards).
    # lrDecaySteps = 0 disables decay; the anchor is totalTimesteps, so it survives restarts
    lrDecayStartSteps: int = 0
    lrDecaySteps: int = 0
    lrDecayFactor: float = 0.2

    # Muon settings, used by models whose ModelConfig.optim is "muon". Kept out of
    # ModelConfig so changing them on resume isn't an architecture mismatch.
    # The Muon update is RMS-matched to Adam (0.2 * sqrt(max(rows, cols))), so it runs
    # on policyLR/criticLR (with decay and the KL factor) times muonLRScale; the
    # Adam half of the model (input layer, output heads, biases, LayerNorm) runs at
    # the plain LR with the same settings as optim = "adam"
    muonLRScale: float = 1.0
    muonMomentum: float = 0.95
    muonNesterov: bool = True
    # Decoupled, as lr * muonLRScale * wd per step. Every Linear here feeds a
    # LayerNorm, so the hidden weights are scale-invariant: decay mainly sets the
    # long-run effective step size (smaller norms = bigger relative steps)
    muonWeightDecay: float = 0.0
    muonNSSteps: int = 5
    muonNSCoeffs: str = "keller"  # "keller" (classic quintic) or "polar" (Polar Express)
    # The input layer (obs -> first hidden) normally stays on Adam, like embeddings
    muonInputLayer: bool = False

    # Scale of the normalized entropy, so it doesn't need changing when the action count changes
    entropyScale: float = 0.018
    # True: entropy only counts available actions
    maskEntropy: bool = False

    clipRange: float = 0.2
    policyTemperature: float = 1

    gaeLambda: float = 0.95
    gaeGamma: float = 0.99
    # Linear gamma ramp: the effective gaeGamma is interpolated from its configured
    # value above to gammaEnd over gammaSteps total timesteps (anchored on
    # totalTimesteps like the LR decay, so it survives restarts), then held at
    # gammaEnd. gammaSteps = 0 disables the ramp (gamma stays gaeGamma). Shorter
    # horizons early make credit assignment easier while the rewards are noisy;
    # lengthening the horizon as the policy stabilizes sees further ahead
    gammaEnd: float = 0
    gammaSteps: int = 0
    rewardClipRange: float = 10  # Clip range for normalized rewards, 0 to disable

    # (adv - mean) / std per minibatch. Keeps the policy gradient scale independent
    # of reward distribution drift, and mean-centers advantages each update (SB3 default)
    normalizeAdvantages: bool = True

    # Uses TF32 tensor cores for matmuls on Ampere+ GPUs (RTX 30xx and up).
    # Noticeably faster learn steps, slightly lower matmul precision, off by default
    useTF32: bool = False

    # Mixed-precision training/inference (fp16 matmuls, fp32 master weights and
    # losses). Roughly 1.5-1.8x faster learn steps plus faster values/actor on
    # tensor-core GPUs. Probabilities, ratios and losses are always computed in fp32
    useFP16: bool = True

    # After the optimizer step(s), a read-only forward pass over this many random samples
    # measures the real update size (Post-Update KL / Clip Fraction / Entropy) for the
    # LR controller. The in-loop KL is taken before the step, so with one step per
    # iteration it only shows numerical noise. 0 = use all the experience
    klEvalSamples: int = 100_000

    # Overlapped collect/learn (LearnerConfig.overlapCollectAndLearn) acts with a
    # policy up to one update behind the one being trained, and trains with the
    # same objective as the sequential loop: ratio and clip against the stored
    # behaviour log probs. That clip is what bounds stale data - with small
    # iterations most samples come from episodes that started several updates
    # earlier. (Decoupled PPO, centering the clip on the pre-update policy, was
    # tried and removed: with one optimizer step per iteration its ratio is exactly
    # 1, the clip never fires, and training collapsed)


# LayerNorm that stays in fp16 under autocast. Autocast runs layer_norm in fp32, so
# every hidden layer paid fp16 -> fp32 LN -> fp32 activation -> fp16 cast for the
# next matmul: ~2.5x the memory traffic, which dominated fwd+bwd at width 1024.
# Statistics still accumulate in fp32 inside the kernel; only gamma/beta are rounded
# to fp16 (the output gets rounded to fp16 before the next matmul either way).
# Same parameters/state_dict keys as nn.LayerNorm, fp32 inputs take the stock path
class HalfLayerNorm(nn.LayerNorm):
    def forward(self, x):
        if x.dtype != torch.float16:
            return super().forward(x)
        with torch.autocast("cuda", enabled=False):
            return nn.functional.layer_norm(
                x, self.normalized_shape, self.weight.half(), self.bias.half(), self.eps)


# In-place is safe here: every activation follows a Linear or LayerNorm, and neither
# needs its own output for backward
inplaceActivations = {"relu", "leakyRelu"}


def makeModel(numInputs, cfg, numOutputs=None):
    layers = []
    for size in cfg.layerSizes:
        layers.append(nn.Linear(numInputs, size))
        if cfg.layerNorm:
            layers.append(HalfLayerNorm(size))
        if cfg.activation in inplaceActivations:
            layers.append(activations[cfg.activation](inplace=True))
        else:
            layers.append(activations[cfg.activation]())
        numInputs = size
    if numOutputs:
        layers.append(nn.Linear(numInputs, numOutputs))
    return nn.Sequential(*layers)


# Ref from https://github.com/Rolv-Arild/EARL-pytorch
# Cross-attention Is All You Need
class AttentionBlock(nn.Module):
    def __init__(self, size, numHeads, activation):
        super().__init__()
        self.numHeads = numHeads
        self.queryNorm, self.tokenNorm, self.ffNorm = HalfLayerNorm(size), HalfLayerNorm(size), HalfLayerNorm(size)
        self.query = nn.Linear(size, size)
        self.keyValue = nn.Linear(size, size * 2)
        self.out = nn.Linear(size, size)
        self.ff = nn.Sequential(nn.Linear(size, size * 4), activations[activation](), nn.Linear(size * 4, size))

        # Starts as identity
        for layer in (self.out, self.ff[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, tokens, empty):
        # PyTorch kernels are slower here (SDPA: 1.5x on fwd+bwd), so it's written out
        q = self.query(self.queryNorm(x)).unflatten(-1, (self.numHeads, -1))
        k, v = self.keyValue(self.tokenNorm(tokens)).unflatten(-1, (2, self.numHeads, -1)).unbind(2)
        scores = torch.einsum("bhd,bnhd->bhn", q, k) / math.sqrt(q.shape[-1])
        weights = scores.masked_fill(empty[:, None], float("-inf")).softmax(-1)
        x = x + self.out(torch.einsum("bhn,bnhd->bhd", weights, v).flatten(1))
        return x + self.ff(self.ffNorm(x))


class AttentionEncoder(nn.Module):
    def __init__(self, querySize, tokenSize, size, numHeads, numBlocks, activation):
        super().__init__()
        assert numBlocks > 0, "attentionBlocks must be at least 1"
        assert numHeads > 0 and size % numHeads == 0, "attentionSize must be a multiple of attentionHeads"
        self.querySize, self.tokenSize = querySize, tokenSize
        self.queryEmbed = nn.Sequential(nn.Linear(querySize, size), activations[activation](), nn.Linear(size, size))
        self.tokenEmbed = nn.Sequential(nn.Linear(tokenSize, size), activations[activation](), nn.Linear(size, size))
        self.blocks = nn.ModuleList(AttentionBlock(size, numHeads, activation) for _ in range(numBlocks))
        self.norm = HalfLayerNorm(size)

    def forward(self, obs):
        tokens = obs[:, self.querySize:].unflatten(1, (-1, self.tokenSize))
        empty = (tokens == 0).all(-1)
        empty[:, 0] = False  # Ball

        x = self.queryEmbed(obs[:, :self.querySize])
        tokens = self.tokenEmbed(tokens)
        for block in self.blocks:
            x = block(x, tokens, empty)
        return self.norm(x)


def policyProbs(models, obs, masks, temperature):
    if "sharedHead" in models:
        obs = models["sharedHead"](obs)
    return maskedProbs(models["policy"](obs) / temperature, masks)


def maskedProbs(logits, masks):
    probs = torch.softmax(logits + actionDisabledLogit * (~masks), -1)
    return probs.clamp(actionMinProb, 1)


def sampleActions(probs, deterministic):
    if deterministic:
        return probs.argmax(1), None
    actions = torch.multinomial(probs, 1, True)
    logProbs = probs.log().gather(-1, actions)
    return actions.flatten(), logProbs.flatten()


def paramVec(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


# Per-phase GPU timing without extra syncs: mark(name) records a CUDA event and
# books the time since the previous mark under `name`. Durations are only read in
# collect(), after the caller's own sync, so timing never stalls the pipeline.
# No-op off CUDA
#
# throttle=True (overlapped collect/learn) also bounds how far the host runs ahead
# of the GPU: each mark first waits for the previous mark's event, so at most one
# phase is queued beyond the one executing. With an unbounded queue (the host
# enqueues a whole learn pass in milliseconds) the collector's small high-priority
# inference replays wait behind the queued learner work regardless of stream
# priority (measured on a WDDM GPU: ~0.8ms per replay with a bounded queue vs
# ~90ms unbounded), which stalled collection for the entire learn phase
class PhaseTimer:
    def __init__(self, device, throttle=False):
        self.enabled = device.type == "cuda"
        self.throttle = throttle and self.enabled
        self.marks = []
        if self.enabled:
            # blocking: a throttled wait sleeps instead of spinning a core the
            # collector's env thread pool needs
            self.last = torch.cuda.Event(enable_timing=True, blocking=self.throttle)
            self.last.record()

    def mark(self, name):
        if not self.enabled:
            return
        if self.throttle:
            self.last.synchronize()
        event = torch.cuda.Event(enable_timing=True, blocking=self.throttle)
        event.record()
        self.marks.append((name, self.last, event))
        self.last = event

    def collect(self, report, prefix="Timing/"):
        if not self.enabled or not self.marks:
            return
        self.last.synchronize()
        totals = {}
        for name, start, end in self.marks:
            totals[name] = totals.get(name, 0) + start.elapsed_time(end) / 1000
        for name, secs in totals.items():
            report[prefix + name] = secs
        self.marks = []


# Same run-ahead bound as PhaseTimer(throttle=True), for chunk loops without marks
# (value passes, post-update eval): each tick waits for the previous tick's work
class GPURunAhead:
    def __init__(self, enabled):
        self.enabled = enabled
        self.prev = None

    def tick(self):
        if not self.enabled:
            return
        if self.prev is not None:
            self.prev.synchronize()
        self.prev = torch.cuda.Event(blocking=True)  # Sleeps, see PhaseTimer
        self.prev.record()


# Returns act() for numpy obs/masks, as one CUDA graph on GPU (far less launch overhead
# per step). Works for anything PPO-shaped: needs .act(obs, masks), .useFP16, .device
def makeActorFor(policy, numPlayers, obsSize, numActions):
    if policy.device.type != "cuda":
        def eagerAct(obs, masks):
            actions, logProbs = policy.act(torch.from_numpy(obs), torch.from_numpy(masks).bool())
            return actions.int().numpy(), logProbs.numpy() if logProbs is not None else None
        return eagerAct
    return GraphedActor(policy, numPlayers, obsSize, numActions)


class PPO:
    def __init__(self, obsSize, numActions, cfg, device, querySize=0, tokenSize=0):
        self.cfg = cfg
        self.device = device
        self.obsSize = obsSize
        self.numActions = numActions
        self.querySize, self.tokenSize = querySize, tokenSize
        if cfg.useTF32 and device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            print("PPO: TF32 matmuls enabled (set ppo.useTF32 = False for full FP32 precision)")
        # fp16 autocast for learn/values/actor; the scaler keeps fp16 gradients from
        # underflowing (no-op on CPU or when disabled, so the fp32 path is unchanged)
        self.useFP16 = cfg.useFP16 and device.type == "cuda"
        # Bounds the host's run-ahead in learn() (see PhaseTimer); the overlapped
        # collect/learn loop turns it on so the collector's inference isn't starved
        self.throttleGPU = False
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.useFP16)
        if self.useFP16:
            print("PPO: FP16 autocast enabled (set ppo.useFP16 = False for full FP32)")
        if not cfg.miniBatchSize:
            cfg.miniBatchSize = cfg.batchSize
        assert cfg.batchSize % cfg.miniBatchSize == 0, "batchSize must be a multiple of miniBatchSize"

        self.models = {}
        assert cfg.attention == bool(querySize), "attention = True needs an attention obs builder (AttentionObs or EnvixityOBSPadded(attention=True)) and vice versa"
        # Layers on the raw obs, behind their own encoder in attention models
        def makeTrunk(modelCfg, numOutputs=None):
            if not cfg.attention:
                return makeModel(obsSize, modelCfg, numOutputs)
            encoder = AttentionEncoder(
                querySize, tokenSize, cfg.attentionSize, cfg.attentionHeads, cfg.attentionBlocks, modelCfg.activation)
            return nn.Sequential(encoder, *makeModel(cfg.attentionSize, modelCfg, numOutputs))

        shared = cfg.sharedHead.layerSizes
        if shared:
            self.models["sharedHead"] = makeTrunk(cfg.sharedHead)
        for name, numOutputs in (("policy", numActions), ("critic", 1)):
            modelCfg = getattr(cfg, name)
            self.models[name] = (makeModel(shared[-1], modelCfg, numOutputs) if shared
                                 else makeTrunk(modelCfg, numOutputs))

        for model in self.models.values():
            model.to(device)
        self.resetOptimizers()

        print("Model parameter counts:")
        total = 0
        for name, model in sorted(self.models.items()):
            count = sum(p.numel() for p in model.parameters())
            total += count
            print(f'\t"{name}": {count:,}')
        print(f"\t[Total]: {total:,}")
        for name, summary in sorted(self.optimSummary.items()):
            print(f'\t"{name}" optimizer: {summary}')

    def setLearningRates(self, policyLR, criticLR, verbose=True):
        if verbose:
            print(f"PPOLearner: Set learning rate to [{policyLR:.6e}, {criticLR:.6e}]")
        lrs = {"policy": policyLR, "critic": criticLR, "sharedHead": min(policyLR, criticLR)}
        for name, optim in self.optims.items():
            for group in optim.param_groups:
                group["lr"] = lrs[name]

    # Rebuilds the optimizers from scratch: fresh state, configured LRs. __init__
    # uses this, and distillation calls it after its phase so PPO doesn't inherit
    # moments built from supervised-loss gradients
    def resetOptimizers(self):
        modelCfgs = {"sharedHead": self.cfg.sharedHead, "policy": self.cfg.policy, "critic": self.cfg.critic}
        self.optims = {}
        self.optimSummary = {}
        for name, model in self.models.items():
            optimType = optims[modelCfgs[name].optim]
            if optimType is MuonAdamW:
                inputLayers, outputLayer = self.muonLayerRoles(name, model)
                groups, self.optimSummary[name] = muonParamGroups(
                    model, inputLayers, outputLayer, self.cfg.muonInputLayer)
                self.optims[name] = MuonAdamW(groups)
                applyMuonConfig(self.optims[name], self.cfg)
                continue
            kwargs = {}
            if self.device.type == "cuda" and optimType in (torch.optim.Adam, torch.optim.AdamW):
                kwargs["fused"] = True  # Same optimizer math in one kernel
            self.optims[name] = optimType(model.parameters(), **kwargs)
        self.setLearningRates(self.cfg.policyLR, self.cfg.criticLR)

    # Which Linears of a model see the raw obs (input layers) and which one produces
    # the logits/value (output layer) - Muon leaves both to Adam. Also tags the
    # attention blocks' fused K|V weight so Muon orthogonalizes K and V separately
    def muonLayerRoles(self, name, model):
        linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
        outputLayer = linears[-1] if name in ("policy", "critic") else None
        encoder = model[0]
        if isinstance(encoder, AttentionEncoder):
            for block in encoder.blocks:
                block.keyValue.weight._muonSplit = 2
            return [encoder.queryEmbed[0], encoder.tokenEmbed[0]], outputLayer
        if name == "sharedHead" or "sharedHead" not in self.models:
            return [linears[0]], outputLayer
        return [], outputLayer

    # Called once per iteration; clamps to [0, 1] so pre-start runs at full LR
    # and past-the-end holds the decayed LR. lrFactor (the KL controller's output)
    # multiplies on top, so it still applies when decay is off
    def applyLRDecay(self, totalTimesteps, report=None, lrFactor=1):
        cfg = self.cfg
        decay = 1
        if cfg.lrDecaySteps:
            progress = min(1.0, max(0.0, (totalTimesteps - cfg.lrDecayStartSteps) / cfg.lrDecaySteps))
            decay = 1 + (cfg.lrDecayFactor - 1) * progress
        policyLR, criticLR = cfg.policyLR * decay * lrFactor, cfg.criticLR * decay * lrFactor
        self.setLearningRates(policyLR, criticLR, verbose=False)
        if report is not None:
            report["LR Decay Factor"] = decay
            report["Policy LR"] = policyLR
            report["Critic LR"] = criticLR

    # The effective gaeGamma at a given timestep count: linear from the configured
    # gaeGamma to gammaEnd over gammaSteps (clamped, so it's held at gammaEnd past
    # the end and at gaeGamma before the start). Same anchor as applyLRDecay -
    # totalTimesteps restores across restarts, so the ramp survives them
    def gaeGammaAt(self, totalTimesteps):
        cfg = self.cfg
        if cfg.gammaSteps <= 0 or cfg.gammaEnd <= 0:
            return cfg.gaeGamma
        progress = min(1.0, max(0.0, totalTimesteps / cfg.gammaSteps))
        return cfg.gaeGamma + (cfg.gammaEnd - cfg.gaeGamma) * progress

    def head(self, obs):
        if "sharedHead" in self.models:
            return self.models["sharedHead"](obs)
        return obs

    def policyProbs(self, obs, masks):
        return policyProbs(self.models, obs, masks, self.cfg.policyTemperature)

    @torch.no_grad()
    def act(self, obs, masks):
        return sampleActions(self.policyProbs(obs, masks), self.cfg.deterministic)

    def copyPolicy(self):
        return {name: copy.deepcopy(model) for name, model in self.models.items() if name != "critic"}

    def makeActor(self, numPlayers, obsSize, numActions):
        return makeActorFor(self, numPlayers, obsSize, numActions)

    def values(self, obs):
        return self.models["critic"](self.head(obs)).flatten()

    # inference_mode: same math as no_grad, slightly less overhead. The outputs are
    # only ever read as numpy (GAE + reports), never recorded by autograd
    @torch.inference_mode()
    def valuesBatched(self, obs):
        if len(obs) == 0:
            return torch.zeros(0, device=self.device)
        with torch.autocast("cuda", enabled=self.useFP16):
            # .float(): experience obs may be stored as fp16 (Learner.obsHalf)
            runAhead = GPURunAhead(self.throttleGPU)
            out = []
            for part in obs.split(self.cfg.miniBatchSize):
                runAhead.tick()
                out.append(self.values(part.float()))
            return torch.cat(out).float()

    # exp: dict of device tensors (obs, masks, actions, logProbs, advantages, targetValues)
    def learn(self, exp, report, teacherPull=None, teacherWeight=0):
        cfg = self.cfg
        timer = PhaseTimer(self.device, self.throttleGPU)
        before = {name: paramVec(model) for name, model in self.models.items()}
        timer.mark("Learn Snapshot")
        sums = {"entropy": 0, "kl": 0, "policyLoss": 0, "criticLoss": 0, "clip": 0, "pull": 0}
        numMinibatches = 0
        gradNorms = {name: [] for name in self.models}
        pullActive =teacherPull is not None and teacherWeight > 0

        expSize = len(exp["actions"])
        assert expSize >= cfg.batchSize, "Collected less experience than batchSize"
        numBatches = expSize // cfg.batchSize

        for epoch in range(cfg.epochs):
            order = torch.randperm(expSize, device=self.device)
            # The last batch takes the leftover experience
            for batchIdx, batch in enumerate(order[:numBatches * cfg.batchSize].split(cfg.batchSize)):
                if batchIdx == numBatches - 1:
                    batch = order[batchIdx * cfg.batchSize:]

                batchAdv = exp["advantages"][batch]
                if cfg.normalizeAdvantages:
                    # Whole-batch stats (not per chunk) so miniBatchSize doesn't change the update.
                    # correction=0: a one-sample leftover batch gives 0, not NaN
                    batchAdv = (batchAdv - batchAdv.mean()) / (batchAdv.std(correction=0) + 1e-8)

                for mb, advantages in zip(batch.split(cfg.miniBatchSize), batchAdv.split(cfg.miniBatchSize)):
                    timer.mark("Learn Other")
                    obs, masks = exp["obs"][mb].float(), exp["masks"][mb]
                    oldLogProbs = exp["logProbs"][mb]
                    sizeRatio = len(mb) / len(batch)
                    timer.mark("Learn Gather")

                    # Matmuls run in fp16 under autocast; everything after the heads
                    # (probabilities, ratios, losses) is computed in fp32 so the PPO
                    # math keeps full precision. Same as policyProbs() + values(),
                    # but the shared head only runs once
                    with torch.autocast("cuda", enabled=self.useFP16):
                        headObs = self.head(obs)
                        logits = self.models["policy"](headObs) / cfg.policyTemperature
                        values = self.models["critic"](headObs).flatten()
                    timer.mark("Learn Forward")

                    probs =torch.softmax(logits.float() + actionDisabledLogit * (~masks), -1).clamp(actionMinProb, 1)
                    logProbsAll = probs.log()  # Reused for the gathered log probs and entropy

                    logProbs = logProbsAll.gather(-1, exp["actions"][mb].unsqueeze(-1)).flatten()

                    entropy = -(logProbsAll * probs).sum(-1)
                    if cfg.maskEntropy:
                        # clamp: a row with <= 1 valid action would divide by
                        # log(1) = 0 (0/0 NaN); real masks sit far above it
                        entropy = entropy / masks.sum(-1).float().clamp(min=2).log()
                    else:
                        entropy = entropy / math.log(masks.shape[-1])
                    entropy = entropy.mean()

                    ratio = torch.exp(logProbs - oldLogProbs)
                    clipped = ratio.clamp(1 - cfg.clipRange, 1 + cfg.clipRange)
                    surrogate = torch.min(ratio * advantages, clipped * advantages)
                    policyLoss = -surrogate.mean()

                    criticLoss = nn.functional.mse_loss(values.float(), exp["targetValues"][mb])
                    timer.mark("Learn Loss")

                    # Teacher pull: a decaying KL toward the transfer teacher, on the
                    # same obs the PPO update runs on. Same scaled backward as the
                    # other terms; the gradient flows through the student probs/values
                    # computed above (teacherPull.loss keeps them live)
                    pullTerm = teacherPull.loss(probs, values, obs, masks) if pullActive else 0
                    timer.mark("Learn Teacher")

                    loss = (policyLoss - entropy * cfg.entropyScale + criticLoss
                            + teacherWeight * pullTerm) * sizeRatio
                    self.scaler.scale(loss).backward()
                    timer.mark("Learn Backward")

                    with torch.no_grad():
                        logRatio = logProbs - oldLogProbs
                        sums["kl"] += ((torch.exp(logRatio) - 1) - logRatio).mean()
                        sums["clip"] += ((ratio - 1).abs() > cfg.clipRange).float().mean()
                        sums["entropy"] += entropy.detach()
                        sums["policyLoss"] += policyLoss.detach()
                        sums["criticLoss"] += criticLoss.detach()
                        if pullActive:
                            sums["pull"] += pullTerm.detach()
                    numMinibatches += 1

                # Unscale before clipping, then step. With fp16 off the scaler is a
                # no-op pass-through, so this is exactly the old fp32 code path
                timer.mark("Learn Other")
                for optim in self.optims.values():
                    self.scaler.unscale_(optim)
                for name, model in self.models.items():
                    gradNorms[name].append(nn.utils.clip_grad_norm_(model.parameters(), 0.5))
                for optim in self.optims.values():
                    self.scaler.step(optim)
                    optim.zero_grad()
                # One update per step cycle keeps GradScaler's per-optimizer
                # "stepped since last update" bookkeeping happy
                self.scaler.update()
                timer.mark("Learn Optimizer")

        report["Policy Entropy"] = (sums["entropy"] / numMinibatches).item()
        report["Mean KL Divergence"] = (sums["kl"] / numMinibatches).item()
        report["Policy Loss"] = (sums["policyLoss"] / numMinibatches).item()
        report["Critic Loss"] = (sums["criticLoss"] / numMinibatches).item()
        report["SB3 Clip Fraction"] = (sums["clip"] / numMinibatches).item()
        if pullActive:
            report["Teacher Pull Loss"] = (sums["pull"] / numMinibatches).item()
        magnitudeNames = {"policy": "Policy", "critic": "Critic", "sharedHead": "Shared Head"}
        for name, model in self.models.items():
            delta = (paramVec(model) - before[name]).norm()
            report[magnitudeNames[name] + " Update Magnitude"] = delta.item()
            # Per-element RMS: comparable across optimizers and model sizes (an RMS-matched
            # Muon step and a typical Adam step both sit near 0.2 * LR)
            report[magnitudeNames[name] + " Update RMS"] = (delta / math.sqrt(before[name].numel())).item()
        timer.mark("Learn Snapshot")

        # Grad norms (pre-clip) and whether any step saw non-finite grads (GradScaler
        # skips those steps; the controller treats it as a health warning)
        nonFinite = 0.0
        for name, norms in gradNorms.items():
            norms = torch.stack([n.float() for n in norms])
            report[magnitudeNames[name] + " Grad Norm"] = norms[torch.isfinite(norms)].mean().item() if torch.isfinite(norms).any() else float("nan")
            nonFinite = max(nonFinite, float((~torch.isfinite(norms)).any().item()))
        report["Non-Finite Grad"] = nonFinite

        self.postUpdateStats(exp, report)
        timer.mark("Learn Post-Update Eval")
        timer.collect(report)

    # Read-only forward pass with the just-updated policy over a random subsample,
    # against the collection-time log probs: the true size of this iteration's update
    @torch.no_grad()
    def postUpdateStats(self, exp, report):
        cfg = self.cfg
        expSize = len(exp["actions"])
        n = expSize if cfg.klEvalSamples <= 0 else min(cfg.klEvalSamples, expSize)
        idx = torch.randperm(expSize, device=self.device)[:n]
        klSum = clipSum = entSum = 0
        runAhead = GPURunAhead(self.throttleGPU)
        for mb in idx.split(cfg.miniBatchSize):
            runAhead.tick()
            obs, masks = exp["obs"][mb].float(), exp["masks"][mb]
            with torch.autocast("cuda", enabled=self.useFP16):
                logits = self.models["policy"](self.head(obs)) / cfg.policyTemperature
            probs = torch.softmax(logits.float() + actionDisabledLogit * (~masks), -1).clamp(actionMinProb, 1)
            logProbsAll = probs.log()
            logProbs = logProbsAll.gather(-1, exp["actions"][mb].unsqueeze(-1)).flatten()
            logRatio = logProbs - exp["logProbs"][mb]
            ratio = torch.exp(logRatio)
            ent =-(logProbsAll * probs).sum(-1)
            if cfg.maskEntropy:
                ent = ent / masks.sum(-1).float().clamp(min=2).log()
            else:
                ent = ent / math.log(masks.shape[-1])
            klSum += ((ratio - 1) - logRatio).sum()
            clipSum += ((ratio - 1).abs() > cfg.clipRange).float().sum()
            entSum += ent.sum()
        report["Post-Update KL"] = (klSum / n).item()
        report["Post-Update Clip Fraction"] = (clipSum / n).item()
        report["Post-Update Entropy"] = (entSum / n).item()

    def attentionConfig(self):
        cfg = self.cfg
        if not cfg.attention:
            return None
        return {"blocks": cfg.attentionBlocks, "heads": cfg.attentionHeads, "size": cfg.attentionSize,
                "querySize": self.querySize, "tokenSize": self.tokenSize}

    def state(self):
        cfg = self.cfg
        return {
            "models": {name: model.state_dict() for name, model in self.models.items()},
            "optims": {name: optim.state_dict() for name, optim in self.optims.items()},
            "scaler": self.scaler.state_dict(),
            "configs": {name: asdict(getattr(cfg, name)) for name in self.models},
            "attention": self.attentionConfig(),
            "obsSize": self.obsSize,
            "numActions": self.numActions,
            "policyTemperature": cfg.policyTemperature,
        }

    def loadState(self, state):
        configs = {name: asdict(getattr(self.cfg, name)) for name in self.models}
        attention = self.attentionConfig()
        # The optimizer isn't architecture: switching it on resume restarts that
        # model's optimizer state below instead of refusing the save
        def arch(cfgs):
            return {name: {k: v for k, v in c.items() if k != "optim"} for name, c in cfgs.items()}
        if arch(state["configs"]) != arch(configs) or state.get("attention", attention) != attention:
            raise RuntimeError(f"Save has different model settings\nSave: {state['configs']} {state.get('attention')}\nNow: {configs} {attention}")
        # policyTemperature is static config (never mutated at runtime), so the
        # config wins over the save's value - but silently changing the acting
        # sharpness on resume is worth surfacing. loadPPO() does restore it: a
        # rebuilt teacher/external opponent carries the save's own identity
        savedTemp = state.get("policyTemperature")
        if savedTemp is not None and savedTemp != self.cfg.policyTemperature:
            print(f"PPOLearner: checkpoint was trained with policyTemperature={savedTemp}, "
                  f"keeping the configured {self.cfg.policyTemperature}")
        for name, model in self.models.items():
            model.load_state_dict(state["models"][name])
        for name, optim in self.optims.items():
            savedOptim = state["configs"][name].get("optim", "adam")
            if savedOptim != configs[name]["optim"]:
                print(f'PPOLearner: "{name}" was saved with optim "{savedOptim}", now '
                      f'"{configs[name]["optim"]}" - starting its optimizer state fresh')
                continue
            try:
                optim.load_state_dict(state["optims"][name])
            except ValueError as e:
                # Same optimizer, different param grouping (e.g. muonInputLayer toggled)
                print(f'PPOLearner: "{name}" optimizer state doesn\'t fit ({e}), starting it fresh')
                self.optims[name] = None
                continue
            if isinstance(optim, MuonAdamW):
                applyMuonConfig(optim, self.cfg)  # The config wins over the saved group options
        if any(optim is None for optim in self.optims.values()):
            # A failed load_state_dict may have left that optimizer half-written:
            # rebuild only those from scratch, keep the loaded ones
            loaded = {name: optim for name, optim in self.optims.items() if optim is not None}
            self.resetOptimizers()
            self.optims.update(loaded)
        if self.useFP16 and isinstance(state.get("scaler"), dict):
            # Older fp32 checkpoints have no scaler state, it re-calibrates in a few steps
            self.scaler.load_state_dict(state["scaler"])
        self.setLearningRates(self.cfg.policyLR, self.cfg.criticLR)


# Rebuilds a saved model (path to a models.pt or its checkpoint folder) as a frozen
# PPO on `device`, using the architecture config stored in the save itself - so the
# rebuilt model's shape can differ from the current run's (resized layers, MLP vs
# attention, different team size via distill's obs adapter). Only what a save can't
# adapt to is validated against the current env: the action space, the obs builder
# kind (attention vs flat) and - when both sides record it - the obs layout and
# action table identity (envVersions, written by Learner.save)
def loadPPO(path, device, numActions, obsQuerySize=0, obsTokenSize=0, envVersions=None, label="Save"):
    if os.path.isdir(path):
        path = os.path.join(path, "models.pt")

    state = torch.load(path, map_location=device)
    obsSize = state["obsSize"]
    if state["numActions"] != numActions:
        raise RuntimeError(
            f"{label} \"{path}\" was trained on a different action space "
            f"({state['numActions']} actions vs {numActions})")

    att = state.get("attention")
    savedEnv = state.get("envVersions")
    # A flat EnvixityObsPadded model can play/teach in an EnvixityObsPadded(attention=True)
    # env: distill's makeEnvixityAttnGather rebuilds its obs from the env's
    flatInAttnEnv = (att is None and obsQuerySize > 0 and envVersions is not None and savedEnv is not None
                     and str(savedEnv.get("obs")) == "envixityobspadded:1"
                     and str(envVersions.get("obs")).startswith("envixityattn:"))
    # Attention presence is checked against the env; the PPO further down is built
    # with the save's own query/token sizes, which the check below just proved equal
    if (att is not None) != (obsQuerySize > 0) and not flatInAttnEnv:
        kind = "an attention" if att is not None else "a flat"
        raise RuntimeError(
            f"{label} \"{path}\" uses {kind} obs layout, but the env "
            f"{'does not' if att is not None else 'does'} - the obs builders don't match")
    if att is not None and (att["querySize"] != obsQuerySize or att["tokenSize"] != obsTokenSize):
        raise RuntimeError(
            f"{label} \"{path}\" has a different attention obs layout "
            f"(query {att['querySize']} vs {obsQuerySize}, token {att['tokenSize']} vs {obsTokenSize})")

    # envVersions: the obs builder version + action table hash of the env the model
    # trained in. Older saves predate it, so a missing entry downgrades to a warning
    # (the size checks above are all that's left to catch a mismatch for those)
    # AdvancedObs and EnvixityObsPadded saves can play/teach in each other's envs:
    # distill's obs adapters convert the env obs (the obs version differs, the action table must not)
    def obsKind(v):
        v = str(v)
        return "adv" if v.startswith("advancedobs:") else "env" if v.startswith("envixityobspadded:") else None
    if (envVersions is not None and savedEnv is not None and savedEnv != envVersions
            and (flatInAttnEnv or {obsKind(savedEnv.get("obs")), obsKind(envVersions.get("obs"))} == {"adv", "env"})):
        savedEnv = dict(savedEnv, obs=envVersions["obs"])
    if envVersions is not None and savedEnv is not None and savedEnv != envVersions:
        raise RuntimeError(
            f"{label} \"{path}\" was trained on a different environment "
            f"(obs {savedEnv.get('obs')} vs {envVersions.get('obs')}, "
            f"action table hash {savedEnv.get('actionTable')} vs {envVersions.get('actionTable')})")
    if envVersions is not None and savedEnv is None:
        print(f"{label} \"{path}\" predates env versioning, its obs layout and "
              f"action table identity can't be verified")

    # Rebuild the architecture from the save's own config
    cfg = PPOConfig()
    cfg.policy = ModelConfig(**state["configs"]["policy"])
    cfg.critic = ModelConfig(**state["configs"]["critic"])
    # No shared head entry in the save = none configured
    cfg.sharedHead = ModelConfig(**state["configs"].get("sharedHead", {"layerSizes": []}))
    querySize = tokenSize = 0
    if att is not None:
        cfg.attention = True
        cfg.attentionBlocks = att["blocks"]
        cfg.attentionHeads = att["heads"]
        cfg.attentionSize = att["size"]
        querySize, tokenSize = att["querySize"], att["tokenSize"]

    ppo = PPO(obsSize, numActions, cfg, device, querySize, tokenSize)
    with torch.no_grad():
        for name, model in ppo.models.items():
            model.load_state_dict(state["models"][name])
            model.eval()  # No-op with the current nets (no dropout/running stats), future-proof
    ppo.cfg.policyTemperature = state.get("policyTemperature", 1)
    return ppo


# Whether a policy gives the same outputs for observations already rounded to fp16:
# under fp16 autocast the first Linear rounds them anyway. Not for attention models,
# whose encoder looks at the raw obs (empty slots are the all-zero ones)
def takesHalfObs(policy):
    if not policy.useFP16:
        return False
    models = getattr(policy, "models", None)
    if models is None:
        return True  # StackedPolicy: flat models only, and it casts to fp16 itself
    first = models["sharedHead"] if "sharedHead" in models else models["policy"]
    return isinstance(first[0], nn.Linear)


# Weights are read in place, so optimizer steps and loads show up in the graph without recapturing
class GraphedActor:
    def __init__(self, ppo, numPlayers, obsSize, numActions):
        self.ppo = ppo
        dev = ppo.device
        # fp16 where the policy rounds to it anyway: half the staging copy and upload
        obsType = torch.float16 if takesHalfObs(ppo) else torch.float32
        self.hostObs = torch.zeros(numPlayers, obsSize, dtype=obsType, pin_memory=True)
        self.hostMasks = torch.zeros(numPlayers, numActions, dtype=torch.uint8, pin_memory=True)
        self.hostActions = torch.zeros(numPlayers, dtype=torch.int32, pin_memory=True)
        self.hostLogProbs = torch.zeros(numPlayers, pin_memory=True)
        self.obs = torch.zeros(numPlayers, obsSize, dtype=obsType, device=dev)
        self.masks = torch.ones(numPlayers, numActions, dtype=torch.uint8, device=dev)

        # Captured on a PRIVATE stream with the current stream's priority. Graph
        # kernel nodes keep the priority of the stream they were captured on, not
        # the one they're replayed on, so the overlap collector's actors need its
        # high priority at capture time (captured at normal priority, replays waited
        # out whole learner kernels: ~15-40ms instead of 0.75ms on a WDDM GPU). It
        # must not be the collector's stream itself: the learner thread enqueues
        # weight publishes and cross-stream waits onto that stream, and work landing
        # on a stream mid-capture gets captured instead of run - a learner wait on a
        # captured event never completes, which froze training at its next sync
        cur = torch.cuda.current_stream()
        with GRAPH_CAPTURE_LOCK:
            # Warm up on the same side stream before capturing, as torch asks
            stream = torch.cuda.Stream(priority=cur.priority)
            stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.run()

            self.graph = torch.cuda.CUDAGraph()
            # thread_local: captures may run on the collector thread while the
            # learner thread issues its own kernels (default "global" mode forbids that)
            with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                self.actions, self.logProbs = self.run()
            cur.wait_stream(stream)

    def run(self):
        # fp16 matmuls, softmax still lands in fp32 (autocast promotes it), so the
        # sampled actions and recorded logProbs stay consistent
        with torch.autocast("cuda", enabled=self.ppo.useFP16):
            actions, logProbs = self.ppo.act(self.obs, self.masks.bool())
        return actions.int(), logProbs

    # launch() queues the upload, replay and download on the current stream without
    # waiting; fetch() reads the results once the caller has synchronized that
    # stream. Lets several actors share one sync (LearnerConfig.batchActorSync).
    # The host buffers are per actor, so launches of different actors don't clash,
    # but an actor must be fetched before it's launched again
    def launch(self, obs, masks):
        self.hostObs.numpy()[:] = obs
        self.hostMasks.numpy()[:] = masks
        self.obs.copy_(self.hostObs, non_blocking=True)
        self.masks.copy_(self.hostMasks, non_blocking=True)
        self.graph.replay()
        self.hostActions.copy_(self.actions, non_blocking=True)
        if self.logProbs is not None:
            self.hostLogProbs.copy_(self.logProbs, non_blocking=True)

    def fetch(self):
        return self.hostActions.numpy().copy(), self.hostLogProbs.numpy().copy() if self.logProbs is not None else None

    def __call__(self, obs, masks):
        self.launch(obs, masks)
        torch.cuda.current_stream().synchronize()
        return self.fetch()
