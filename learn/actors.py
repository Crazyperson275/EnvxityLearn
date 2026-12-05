"""Actors: act() over numpy obs/masks, eager on CPU and a CUDA graph on GPU."""
import threading

import torch
from torch import nn

from .models import AttentionEncoder, policyProbs, sampleActions

# Held while a CUDA graph is captured (GraphedActor), around empty_cache() calls, and
# around everything that draws from torch's CUDA generator (graph replays, randomOrder).
# Captures run on both threads in overlap mode (opponent actors on the collector,
# skill-match actors on the learner); torch.cuda.graph() itself does a device sync
# + empty_cache() on entry, and freeing cached memory while another thread is
# mid-capture is unsafe, so they must never interleave. A capture also flags the shared
# generator as capturing, and on torch 2.11 any other thread's draw then raises
# "Offset increment outside graph capture encountered unexpectedly"
GRAPH_CAPTURE_LOCK = threading.RLock()


# A frozen policy version duck-typed to what makeActorFor needs (no critic, no optimizer)
class StaticPolicy:
    def __init__(self, models, device, useFP16, temperature, deterministic=False):
        self.deterministic = deterministic
        self.models = models
        self.device = device
        self.useFP16 = useFP16
        self.temperature = temperature

    @torch.no_grad()
    def act(self, obs, masks):
        return sampleActions(policyProbs(self.models, obs, masks, self.temperature), self.deterministic)


# The models policyProbs runs, in order
def policyModelNames(models):
    return [name for name in ("sharedHead", "policy") if name in models]


# Returns act() for numpy obs/masks, as one CUDA graph on GPU (far less launch overhead
# per step). Works for anything PPO-shaped: needs .act(obs, masks), .useFP16, .device
def makeActorFor(policy, numPlayers, obsSize, numActions):
    if policy.device.type != "cuda":
        def eagerAct(obs, masks):
            actions, logProbs = policy.act(torch.from_numpy(obs), torch.from_numpy(masks).bool())
            return actions.int().numpy(), logProbs.numpy() if logProbs is not None else None
        return eagerAct
    return GraphedActor(policy, numPlayers, obsSize, numActions)


# Whether a policy gives the same outputs for observations already rounded to fp16:
# under fp16 autocast the first Linear rounds them anyway. Attention encoders also
# test the raw obs for all-zero (empty) tokens, which rounding can't change: every
# present token of AttentionObs / EnvixityOBSPadded(attention=True) has a 1.0 type flag
def takesHalfObs(policy):
    if not policy.useFP16:
        return False
    models = getattr(policy, "models", None)
    if models is None:
        return True  # (Vmap)StackedPolicy: flat models cast to fp16 themselves, attention takes it (below)
    first = models["sharedHead"] if "sharedHead" in models else models["policy"]
    return isinstance(first[0], (nn.Linear, AttentionEncoder))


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
        with GRAPH_CAPTURE_LOCK:  # Sampling draws from the shared CUDA generator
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
