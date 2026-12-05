"""Several same-shaped frozen policy versions as one batched forward."""
import copy

import torch
from torch import nn

from .actors import policyModelNames
from .models import AttentionBlock, AttentionEncoder, HalfLayerNorm, maskedProbs, sampleActions


def hasAttention(models):
    return any(isinstance(m, AttentionEncoder) for name in policyModelNames(models) for m in models[name].modules())


# What versions must share to run as one stacked forward (see StackedPolicy), or None
# if this one can't be stacked. Deliberately an allowlist: anything StackedPolicy
# doesn't replicate exactly (another activation, an obs projection) keeps its own
# actor. Attention models stack through VmapStackedPolicy instead
def stackSignature(version, obsSize, defaultTemperature, useFP16):
    models = version["models"]
    if version.get("adapter") is not None or version.get("obsSize", obsSize) != obsSize:
        return None
    if "policy" not in models or not set(models) <= {"sharedHead", "policy"}:
        return None
    signature = [version.get("temperature", defaultTemperature), useFP16]
    if hasAttention(models):
        # VmapStackedPolicy runs the modules themselves, so the same architecture is
        # enough: repr() has every layer, size and activation, numHeads isn't in it
        for name in policyModelNames(models):
            heads = tuple(m.numHeads for m in models[name].modules() if isinstance(m, AttentionBlock))
            signature.append((name, repr(models[name]), heads))
        return ("vmap", *signature)
    for name in policyModelNames(models):
        if type(models[name]) is not nn.Sequential:
            return None
        signature.append(name)
        for layer in models[name]:
            if type(layer) is nn.Linear and layer.bias is not None:
                signature.append(("linear", layer.in_features, layer.out_features))
            elif type(layer) is HalfLayerNorm and layer.elementwise_affine and layer.bias is not None:
                signature.append(("norm", tuple(layer.normalized_shape), layer.eps))
            elif type(layer) is nn.ReLU:
                signature.append("relu")
            else:
                return None
    return tuple(signature)


# Several frozen versions with the same signature as ONE batched forward: each member's
# weights are one slice of a stacked tensor and member i acts on obs rows
# [i * perMember, (i + 1) * perMember). A small forward per version costs nearly as
# much as the whole live actor, mostly launch overhead.
# The weights are COPIED here, so only versions that never change in place may be
# stacked (never a single group, which covers the exploiter phase's refilled main)
class StackedPolicy:
    def __init__(self, policies, perMember):
        first = policies[0]
        self.device, self.useFP16, self.temperature = first.device, first.useFP16, first.temperature
        self.numMembers, self.perMember = len(policies), perMember
        dtype = torch.float16 if self.useFP16 else torch.float32
        self.ops = []
        for name in policyModelNames(first.models):
            seqs = [policy.models[name] for policy in policies]
            for i, layer in enumerate(seqs[0]):
                if type(layer) is nn.ReLU:
                    self.ops.append(("relu", None, None, None))
                    continue
                weight = torch.stack([seq[i].weight.detach() for seq in seqs])
                bias = torch.stack([seq[i].bias.detach() for seq in seqs]).unsqueeze(1)
                if type(layer) is nn.Linear:
                    self.ops.append(("linear", weight.to(dtype).mT.contiguous(), bias.to(dtype), None))
                else:
                    # Kept fp32, see act()
                    self.ops.append(("norm", weight.float().unsqueeze(1), bias.float(), layer.eps))

    @torch.no_grad()
    def act(self, obs, masks):
        x = obs.view(self.numMembers, self.perMember, -1)
        if self.useFP16:
            x = x.half()
        for kind, weight, bias, eps in self.ops:
            if kind == "linear":
                x = torch.baddbmm(bias.expand(-1, self.perMember, -1), x, weight)
            elif kind == "norm":
                # HalfLayerNorm normalizes and applies the affine with one rounding to the
                # input's precision. Per-member affines can't be fused into layer_norm, so
                # both run in fp32 (rounding in between was 4x further from per-version)
                with torch.autocast("cuda", enabled=False):
                    y = nn.functional.layer_norm(x.float(), x.shape[-1:], eps=eps)
                    x = torch.addcmul(bias, y, weight).to(x.dtype)
            else:
                x = torch.relu_(x)
        return sampleActions(maskedProbs(x.flatten(0, 1) / self.temperature, masks), False)


# StackedPolicy for any architecture (used for attention models): torch.func.vmap over
# the members' stacked weights, each running the model's own forward. Same contract as
# StackedPolicy: copied weights, member i acts on rows [i * perMember, (i + 1) * perMember)
class VmapStackedPolicy:
    def __init__(self, policies, perMember):
        first = policies[0]
        self.device, self.useFP16, self.temperature = first.device, first.useFP16, first.temperature
        self.numMembers, self.perMember = len(policies), perMember
        self.names = policyModelNames(first.models)
        self.base = {name: copy.deepcopy(first.models[name]) for name in self.names}  # Forward code only
        self.params = {}
        for name in self.names:
            params, buffers = torch.func.stack_module_state([policy.models[name] for policy in policies])
            self.params[name] = {k: v.detach() for k, v in {**params, **buffers}.items()}

    def logits(self, params, x):
        for name in self.names:
            x = torch.func.functional_call(self.base[name], params[name], (x,))
        return x

    @torch.no_grad()
    def act(self, obs, masks):
        x = torch.vmap(self.logits)(self.params, obs.view(self.numMembers, self.perMember, -1))
        return sampleActions(maskedProbs(x.flatten(0, 1) / self.temperature, masks), False)


def makeStackedPolicy(policies, perMember):
    return (VmapStackedPolicy if hasAttention(policies[0].models) else StackedPolicy)(policies, perMember)
