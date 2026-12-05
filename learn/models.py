"""Model configs, layers and the policy's action distribution."""
import math
from dataclasses import dataclass, field

import torch
from torch import nn

actionDisabledLogit = -1e10
actionMinProb = 1e-11

activations = {"relu": nn.ReLU, "leakyRelu": nn.LeakyReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "gelu": nn.GELU}


@dataclass
class ModelConfig:
    layerSizes: list = field(default_factory=lambda: [256, 256, 256])
    activation: str = "relu"
    optim: str = "adam"
    layerNorm: bool = True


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
        # Token 0 (the ball) is never masked. Not an in-place write, so vmap can batch it
        empty = (tokens == 0).all(-1) & (torch.arange(tokens.shape[1], device=obs.device) > 0)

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
