from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .galactus import GalactusActor, GalactusController
from .ppo import HalfLayerNorm, makeActorFor, maskedProbs, policyProbs, sampleActions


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


# What versions must share to run as one stacked forward (see StackedPolicy), or None
# if this one can't be stacked. Deliberately an allowlist: anything StackedPolicy
# doesn't replicate exactly (another activation, attention, an obs projection) keeps
# its own actor
def stackSignature(version, obsSize, defaultTemperature, useFP16):
    models = version["models"]
    if version.get("adapter") is not None or version.get("obsSize", obsSize) != obsSize:
        return None
    if "policy" not in models or not set(models) <= {"sharedHead", "policy"}:
        return None
    signature = [version.get("temperature", defaultTemperature), useFP16]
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


# One actor call per pass of collect(): a single group's actor, or one stacked actor
# for several groups
@dataclass(eq=False)
class InferUnit:
    playerIdx: np.ndarray  # Obs rows fed to the actor (stacked: padding repeats a player)
    actor: object
    outIdx: np.ndarray     # The players that get actions...
    rows: object           # ...taken from these rows of the actor's output
    # (version id, StaticPolicy, rows of the output), for the log prob check
    members: tuple = ()
    key: tuple = ()        # Stacked only: what the actor was built from, to reuse it


def shortTs(ts):
    return f"{ts / 1e6:.1f}M" if ts >= 1e6 else f"{ts / 1e3:.0f}k"


# Wraps an actor so it sees the adapter's projected obs. A named helper instead of
# an inline closure because deploy() builds several actors per loop - a closure
# defined there would capture the loop variables late and project every external
# with the last iteration's adapter
def projectedActor(actor, adapter):
    def act(obs, masks):
        return actor(adapter.projectNumpy(obs), masks)
    return act


@dataclass
class PFSPConfig:
    # Prioritized fictitious self-play for the past opponents: sample versions
    # weighted by a priority from the agent's measured win rate against them
    # (tracked from the past-opponent games themselves) instead of uniformly
    enabled: bool = False

    # Distinct versions played against at once, each driving an equal share of the
    # past-opponent games (capped by the version pool and game count). Sampled
    # without replacement, so they're always different versions
    numOpponents: int = 4

    ema: float = 0.01  # Win-rate EMA step per finished past-opponent game
    explore: float = 0.1  # Fraction of picks kept uniform, refreshing stale estimates

    # Priority as a function of the agent's win rate p against a version: max at
    # p <= hardWinRate, fading linearly to 0 at easyWinRate (dominated versions leave
    # the rotation); unmeasured versions count as hard
    hardWinRate: float = 0.5
    easyWinRate: float = 0.85

    reselectEvery: int = 4  # Iterations between re-picks (each switch re-captures CUDA graphs)
    # Per reselect, unplayed past versions look easier to the picker, as if their win
    # rate drifted toward 1 (not externals). The measured winRate itself isn't changed
    stalenessRate: float = 0.02

    # Minimum total sampling probability reserved for the external opponents
    # (cfg.externalOpponents) when PFSP would otherwise give them less: they're few
    # against a pool of past versions, so once beaten they'd fade to ~explore share
    # and the agent would forget how to play them. 0 = PFSP free rein. When it
    # binds, each external gets externalFloor / numExternals and the regular
    # versions keep their relative weights within the remaining 1 - externalFloor.
    # Applies to the per-draw distribution - the deployed versions are still
    # sampled without replacement, so one rotation's realized external share varies
    externalFloor: float = 0

    # Published main exploiters (cfg.exploiter) get their own slice of the
    # past-opponent games instead of competing in the numOpponents draw (where one
    # version can never hold more than 1/numOpponents of the games). While any of
    # them is still a threat (unmeasured or agent win rate < easyWinRate) the slice
    # is exploiterFloor of the past-opponent games - AlphaStar's main agents spend
    # ~15% of all games on exploiters they haven't beaten yet; at
    # pastOpponentChance 0.2 a 0.4 floor is 8%. Once all are beaten it shrinks to
    # exploiterCheckShare (at least one game), a permanent check-in that catches the
    # agent forgetting how to beat one. Whenever the share that applies is 0,
    # exploiters join the regular draw instead
    exploiterFloor: float = 0.4
    exploiterCheckShare: float = 0.03
    # Distinct exploiters in the slice at once, picked by AlphaStar's f_hard =
    # (1 - winRate)^2 (unmeasured = 1) plus the explore share, without replacement
    exploiterOpponents: int = 2
    # Win-rate EMA step for exploiters: slower than ema, so one lucky stretch can't
    # mark an exploiter beaten (it then only comes back through the check-in share)
    exploiterEma: float = 0.01


# One deployed past version and the games/players it drives
@dataclass(eq=False)
class OpponentGroup:
    id: str  # Version identity (uuid for this run's snapshots, content hash for externals)
    gameIdx: np.ndarray
    playerIdx: np.ndarray
    actor: object  # None when the group runs inside a stacked actor (see InferUnit)


# Runs the orange side of some games with saved policy versions instead of the
# live policy, diversifying self-play beyond "beat your own mirror". Opponent-side
# experience is still collected (for the reward pipeline) but never trained on; the
# Learner filters those players out.
#
# The pool is this run's saved versions plus any external opponents from
# cfg.externalOpponents (previously trained models, loaded by PolicyVersions and
# marked "external" - they carry a name instead of timesteps, and keep their own
# obs size/temperature, with an obs projection when they were trained on a
# different team size). With externals configured the pool is non-empty from the
# first iteration of a fresh run.
#
# Version selection is either uniform (a single version, re-picked whenever a new
# one is saved) or PFSP, which deploys numOpponents distinct versions at once -
# the past-opponent games are split evenly between them - sampled weighted by
# priority from the agent's tracked win rate: competitive versions dominate the
# rotation while dominated ones fade out (externalFloor can veto the fading for
# the externals)
class PastOpponentManager:
    galactus = None  # Class level too: ExploiterOpponents skips __init__

    def __init__(self, learner):
        cfg = learner.cfg
        self.versions = learner.versions
        self.envSet = learner.envSet
        self.pfsp = cfg.pfsp
        if not 0 <= self.pfsp.externalFloor < 1:
            raise ValueError(f"pfsp.externalFloor must be in [0, 1), got {self.pfsp.externalFloor}")
        # Own rng: refresh() runs on the collector thread (overlap mode) while the
        # learner thread uses the learner's rng, and np.random Generators aren't
        # safe to share across threads
        self.rng = np.random.default_rng(max(cfg.randomSeed, 0) + 1)
        self.groups = []
        self.inferUnits = []  # What collect() calls to act for the groups
        self.seenNewest = None
        self.iterationsSincePick = 0
        # Set by the learner thread after a new version is saved; the collector
        # thread rebuilds its actors between passes (CUDA graph capture lives there)
        self.refreshDue = False
        # External actors cached across rotations, keyed (id, numPlayers, obsSize) -
        # exactly GraphedActor's captured batch shape, so a chunk-size change maps
        # to a different entry instead of replaying a wrong-shape graph. LRU order,
        # capped at two shapes per external so one returning after a gap reuses its
        # graph instead of recapturing (regular versions aren't cached: their
        # weights are stale snapshots anyway, and the pool churns through them)
        self.externalActors = OrderedDict()
        # Per game: the version playing it, and whether its running episode started
        # under another opponent (that result isn't counted)
        self.gameOwner = {}
        self.skipGame = np.zeros(len(learner.envSet.arenaPlayerStartIdx), bool)
        self.playerGame = learner.playerGame
        # Made on the first GalactusV2 deploy, holds its per-player decision state
        # (see the class attribute)

        # The last games, so game 0 (what render mode shows) stays self-play
        numGames = len(self.envSet.arenaPlayerStartIdx)
        numPastGames = min(int(round(cfg.pastOpponentChance * numGames)), numGames - 1)
        self.gameIdx = np.arange(numGames - numPastGames, numGames)
        teams = self.envSet.getStats()["team"]
        self.playerIdx = np.flatnonzero(np.isin(learner.playerGame, self.gameIdx) & (teams == 1))
        self.gamePlayers = learner.playerGame[self.playerIdx]
        print(f"PastOpponents: {numPastGames}/{numGames} games train against saved versions "
              f"({len(self.playerIdx)} opponent players)")
        if numPastGames == 0:
            print(f"PastOpponents: WARNING: pastOpponentChance={cfg.pastOpponentChance} rounds to "
                  f"0 games at numGames={numGames}, no past opponents will ever play")

        self.ppo = learner.ppo
        self.refresh()
        self.skipGame[:] = False  # No episode has started yet

    def refresh(self, report=None):
        versions = self.versions.versions if self.versions else []
        if self.groups and report is not None:
            self.reportDeployed(report)
        if not versions:
            return  # Fresh run without external opponents: the first version appears after iteration 1
        # Newest regular version: the "a new one was saved" token. Externals carry
        # no timesteps and never affect it (None until the first version exists,
        # which is still a valid nothing-new token)
        newest = max((v["timesteps"] for v in versions if not v.get("external")), default=None)

        if not self.pfsp.enabled:
            # Uniform: keep the same single version until a new one is saved
            if self.groups and newest == self.seenNewest:
                return
            picked = [versions[int(self.rng.integers(len(versions)))]]
        else:
            # PFSP: re-pick every reselectEvery iterations, or right away when a new
            # version appears or a deployed one falls out of the pool
            pool = {v["id"] for v in versions}
            deployed = {g.id for g in self.groups}
            if (self.groups and deployed <= pool and newest == self.seenNewest
                    and self.iterationsSincePick + 1 < self.pfsp.reselectEvery):
                self.iterationsSincePick += 1
                return
            self.iterationsSincePick = 0

            # The agent only ever improves, so an old measurement overrates the
            # opponent: unplayed versions build up staleness, which only the picker
            # reads (see priorities). Externals are fixed opponents, left alone
            for v in versions:
                if (v["id"] not in deployed and v["winRate"] is not None
                        and not v.get("external")):
                    stale = v.get("staleness", 0)
                    v["staleness"] = stale + self.pfsp.stalenessRate * (1 - stale)

            # Exploiters play their own slice (the last games), the rest of the pool
            # the remaining games; each side sampled without replacement
            exploiters = [v for v in versions if v.get("exploiter")]
            regular = [v for v in versions if not v.get("exploiter")]
            numX = self.exploiterGames(exploiters, regular)
            if numX == 0:
                regular = versions  # No slice: exploiters compete in the regular draw
            split = len(self.gameIdx) - numX
            pickedR = self.sample(regular, split) if split > 0 else []
            pickedX = self.sampleExploiters(exploiters, numX) if numX > 0 else []
            chunks = (np.array_split(self.gameIdx[:split], len(pickedR)) if pickedR else []) \
                + (np.array_split(self.gameIdx[split:], len(pickedX)) if pickedX else [])
            self.deploy(pickedR + pickedX, chunks)
            self.seenNewest = newest
            self.reportDeployed(report, announce=True)
            return

        self.deploy(picked)
        self.seenNewest = newest
        self.reportDeployed(report, announce=True)

    # Builds (or reuses) the actor for an external opponent at a given chunk shape
    def externalActor(self, version, playerIdx):
        obsSize = version.get("obsSize", self.envSet.obsSize)
        key = (version["id"], len(playerIdx), obsSize)
        cached = self.externalActors.get(key)
        if cached is not None:
            self.externalActors.move_to_end(key)
            hostObs = getattr(cached, "hostObs", None)
            if hostObs is not None:  # GraphedActor: the key is its captured shape
                assert tuple(hostObs.shape) == key[1:], "cached external actor shape mismatch"
            return cached

        ppo = self.ppo
        actor = makeActorFor(StaticPolicy(version["models"], ppo.device, ppo.useFP16,
                                          version.get("temperature", ppo.cfg.policyTemperature),
                                          version.get("deterministic", False)),
                             key[1], key[2], self.envSet.numActions)
        if version.get("adapter") is not None:
            actor = projectedActor(actor, version["adapter"])
        self.externalActors[key] = actor
        for stale in [k for k in self.externalActors if k[0] == version["id"]][:-2]:
            del self.externalActors[stale]
        return actor

    def deploy(self, picked, chunks=None):
        if not picked:
            # No versions to play (or no past games at all, e.g. render mode's
            # single self-play game) - the collect loop skips empty group lists
            self.dropActors()
            return
        # Contiguous, near-equal game chunks (unless given); a re-picked regular
        # version keeps its old actor (and CUDA graph) when its chunk is unchanged,
        # externals reuse theirs through the cache whenever the chunk shape matches
        if chunks is None:
            chunks = np.array_split(self.gameIdx, len(picked))
        entries = []
        for chunk, version in zip(chunks, picked):
            playerIdx = self.playerIdx[np.isin(self.gamePlayers, chunk)]
            # A chunk can round down to 0 games (pastOpponentChance too small
            # for numGames); deploying it would build a 0-player actor
            if len(playerIdx):
                entries.append((chunk, version, playerIdx))
                for game in chunk:
                    if self.gameOwner.get(game) != version["id"]:
                        self.gameOwner[game] = version["id"]
                        # An ended game resets before its next step, so it starts clean
                        self.skipGame[game] = self.envSet.terminals[game] == 0

        # Same-architecture versions share one forward, everything else gets its own
        ppo = self.ppo
        buckets = {}
        if ppo.device.type == "cuda":
            for entry in entries:
                signature = stackSignature(entry[1], self.envSet.obsSize,
                                           ppo.cfg.policyTemperature, ppo.useFP16)
                if signature is not None:
                    buckets.setdefault(signature, []).append(entry)
        buckets = [members for members in buckets.values() if len(members) > 1]
        stacked = {id(entry) for members in buckets for entry in members}

        groups, units = [], []
        for entry in entries:
            chunk, version, playerIdx = entry
            if id(entry) in stacked:
                groups.append(OpponentGroup(version["id"], chunk, playerIdx, None))
                continue
            group = None
            if not version.get("external"):
                # A group that was stacked until now has no actor to reuse
                group = next((g for g in self.groups if g.id == version["id"] and g.actor is not None
                              and np.array_equal(g.gameIdx, chunk)), None)
            if group is None:
                if not version.get("external"):
                    actor = makeActorFor(self.staticPolicy(version), len(playerIdx),
                                         self.envSet.obsSize, self.envSet.numActions)
                else:
                    actor = self.externalActor(version, playerIdx)
                    if version.get("galactus"):
                        if self.galactus is None:
                            self.galactus = GalactusController(self.envSet, self.playerGame)
                        actor = GalactusActor(self.galactus, actor, playerIdx)
                group = OpponentGroup(version["id"], chunk, playerIdx, actor)
            groups.append(group)
            # Externals behind an adapter aren't actors over raw obs, nothing to check
            policy = getattr(group.actor, "ppo", None)
            members = ((group.id, policy, slice(0, len(playerIdx))),) if isinstance(policy, StaticPolicy) else ()
            units.append(InferUnit(group.playerIdx, group.actor, group.playerIdx, slice(None), members))
        for members in buckets:
            units.append(self.stackedUnit(members))
        self.groups = groups
        self.inferUnits = units
        if self.galactus is not None:
            driven = [g.playerIdx for g in groups if isinstance(g.actor, GalactusActor)]
            self.galactus.setPlayers(np.concatenate(driven) if driven else [])

    def staticPolicy(self, version):
        ppo = self.ppo
        return StaticPolicy(version["models"], ppo.device, ppo.useFP16,
                            version.get("temperature", ppo.cfg.policyTemperature))

    # One actor for several (chunk, version, playerIdx) entries. Chunks differ by a game
    # or so: each is padded to the largest with a repeated player, whose output is dropped
    def stackedUnit(self, entries):
        key = tuple((version["id"], tuple(playerIdx)) for _, version, playerIdx in entries)
        for unit in self.inferUnits:
            if unit.key == key:
                return unit  # Same versions on the same players: keep its CUDA graph
        perMember = max(len(playerIdx) for _, _, playerIdx in entries)
        policies = [self.staticPolicy(version) for _, version, _ in entries]
        playerIdx = np.concatenate([np.pad(idx, (0, perMember - len(idx)), mode="edge") for _, _, idx in entries])
        rows = np.concatenate([np.arange(len(idx)) + i * perMember for i, (_, _, idx) in enumerate(entries)])
        actor = makeActorFor(StackedPolicy(policies, perMember), len(playerIdx),
                             self.envSet.obsSize, self.envSet.numActions)
        members = tuple((version["id"], policy, slice(i * perMember, i * perMember + len(idx)))
                        for i, ((_, version, idx), policy) in enumerate(zip(entries, policies)))
        return InferUnit(playerIdx, actor, playerIdx[rows], rows, members, key)

    # Forgets every group and actor, the next refresh() deploys from scratch
    def dropActors(self):
        self.groups = []
        self.inferUnits = []
        self.externalActors.clear()
        if self.galactus is not None:
            self.galactus.setPlayers([])

    # Weighted sampling without replacement from the priority distribution
    def sample(self, versions, numGames=None):
        if not versions:
            return []
        numGames = len(self.gameIdx) if numGames is None else numGames
        k = min(self.pfsp.numOpponents, len(versions), numGames)
        idx = self.rng.choice(len(versions), size=k, replace=False, p=self.priorities(versions))
        return [versions[int(i)] for i in idx]

    # Size of the exploiter slice (see PFSPConfig.exploiterFloor): the floor while
    # any exploiter is still a threat, else the check-in share; at least one game
    # whenever exploiters exist and a share is set, and never every game while
    # there's a regular pool to play too
    def exploiterGames(self, exploiters, regular):
        pfsp = self.pfsp
        if not exploiters:
            return 0
        if not regular:
            return len(self.gameIdx)
        threat = any(v["winRate"] is None or v["winRate"] < pfsp.easyWinRate for v in exploiters)
        share = pfsp.exploiterFloor if threat else pfsp.exploiterCheckShare
        if share <= 0:
            return 0
        return min(max(int(round(share * len(self.gameIdx))), 1), len(self.gameIdx) - 1)

    # AlphaStar's f_hard over the exploiters: (1 - winRate)^2, unmeasured = 1, plus
    # the explore share so beaten ones still rotate through the check-in games
    def sampleExploiters(self, exploiters, numGames):
        pfsp = self.pfsp
        weights = np.array([1.0 if v["winRate"] is None else (1 - v["winRate"]) ** 2 for v in exploiters])
        # The tiny floor keeps every entry drawable with explore = 0
        probs = np.full(len(exploiters), pfsp.explore / len(exploiters) + 1e-9)
        if weights.sum() > 0:
            probs += (1 - pfsp.explore) * weights / weights.sum()
        probs /= probs.sum()
        k = min(max(pfsp.exploiterOpponents, 1), len(exploiters), numGames)
        idx = self.rng.choice(len(exploiters), size=k, replace=False, p=probs)
        return [exploiters[int(i)] for i in idx]

    def reportDeployed(self, report, announce=False):
        if report is None or not self.groups:
            return
        byId = {v["id"]: v for v in (self.versions.versions if self.versions else [])}
        report["Opponent Versions"] = "+".join(self.label(byId.get(g.id)) for g in self.groups)
        rates = [byId[g.id]["winRate"] for g in self.groups
                 if g.id in byId and byId[g.id]["winRate"] is not None]
        if rates:
            report["Opponent Win Rate"] = float(np.mean(rates))
        if any(v.get("exploiter") for v in byId.values()):
            # Share of the past-opponent games the exploiter slice holds right now
            report["Opponent Exploiter Games"] = sum(
                len(g.gameIdx) for g in self.groups if byId.get(g.id, {}).get("exploiter")) / len(self.gameIdx)
        # Per-external series for wandb: the live agent's tracked win rate against
        # each external opponent. Logged for the whole external pool, not just the
        # deployed ones, so the lines stay continuous across PFSP rotations. Win
        # rate only once measured (None just means not played yet); games always,
        # as the sample count behind the estimate. The "External/" prefix makes
        # wandb group these into their own panel section
        for v in (self.versions.versions if self.versions else []):
            if not v.get("external"):
                continue
            if v["winRate"] is not None:
                report[f"External/{v['name']} Win Rate"] = v["winRate"]
            report[f"External/{v['name']} Games"] = v["games"]
        if announce:
            parts = []
            for g in self.groups:
                v = byId.get(g.id)
                note = (f" (agent win rate {v['winRate']:.0%} over {v['games']} games)"
                        if v is not None and v["winRate"] is not None else "")
                parts.append(f"{self.label(v)}{note}")
            print("PastOpponents: now playing " + ", ".join(parts))

    @staticmethod
    def label(version):
        if version is None:
            return "?"  # Deployed version left the pool between refreshes
        return version.get("name") or shortTs(version["timesteps"])

    # Sampling distribution: (1 - explore) spread over priorities plus explore kept
    # uniform, so stale and unmeasured versions keep coming back for re-measurement
    def priorities(self, versions):
        pfsp = self.pfsp
        def weight(v):
            if v["winRate"] is None:
                return 1
            rate = v["winRate"] + v.get("staleness", 0) * (1 - v["winRate"])
            return np.clip((pfsp.easyWinRate - rate) / (pfsp.easyWinRate - pfsp.hardWinRate), 0, 1)

        weights = np.array([weight(v) for v in versions])
        # The tiny floor keeps every entry drawable with explore = 0
        probs = np.full(len(versions), pfsp.explore / len(versions) + 1e-9)
        if weights.sum() > 0:
            probs += (1 - pfsp.explore) * weights / weights.sum()
        probs /= probs.sum()

        # External floor, mass-based so it's a true guarantee: when the externals'
        # total is under the floor they're set to exactly floor (split evenly) and
        # the regulars are scaled to fill the rest, keeping their relative weights.
        # No renormalize afterwards, so nothing can drift back under the floor
        # Exploiter snapshots are externals too, but the floor isn't for them (they
        # only reach this draw when they have no slice, see exploiterGames)
        floor = pfsp.externalFloor
        if floor > 0:
            ext = np.array([v.get("external", False) and not v.get("exploiter") for v in versions])
            if ext.any() and probs[ext].sum() < floor:
                probs[ext] = floor / ext.sum()
                probs[~ext] *= (1 - floor) / probs[~ext].sum()
        return probs

    # Win/loss tracking: goal-terminal past-opponent games decide a winner by ball
    # position (same read as PolicyVersions' skill matches); truncations have none.
    # Externals update through this same path, with the same EMA rule. A game's first
    # result after its opponent changed is dropped: both versions played that episode
    def recordOutcomes(self, envSet, report):
        byId = {v["id"]: v for v in self.versions.versions} if self.versions else {}
        ballPos = None
        for g in self.groups:
            version = byId.get(g.id)
            if version is None:
                continue  # Evicted from the pool; refresh() re-picks next iteration
            done = g.gameIdx[envSet.terminals[g.gameIdx] != 0]
            counted = done[~self.skipGame[done]]
            self.skipGame[done] = False
            ended = counted[envSet.terminals[counted] == 1]
            if not len(ended):
                continue
            if ballPos is None:  # Only paid on the rare steps where a game ended
                ballPos = envSet.getBallPos()
            won = ballPos[ended, 1] >= 0  # Ball in orange's goal = the version conceded
            winRate = version["winRate"]
            ema = self.pfsp.ema
            if version.get("exploiter"):
                # Slow EMA from a 50% prior, not the first result: a first-game win
                # would otherwise read as "beaten" (>= easyWinRate) and shrink the
                # exploiter slice to the check-in share before anything was measured
                ema = self.pfsp.exploiterEma
                if winRate is None:
                    winRate = 0.5
            for result in won:
                winRate = float(result) if winRate is None else winRate + ema * (result - winRate)
            version["winRate"] = float(winRate)
            version["staleness"] = 0
            version["games"] += len(ended)
        self.reportDeployed(report)
