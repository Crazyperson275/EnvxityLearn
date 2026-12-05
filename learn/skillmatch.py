import time

import numpy as np
import torch

from . import bradleyterry
from .opponents import StaticPolicy
from .ppo import GraphedActor, makeActorFor


# PolicyVersions' skill tracker: rating games against old versions and the Bradley-Terry fit
class SkillMatchMixin:
    # One goal between the live agent and the version at oldNode
    def recordGoal(self, mode, oldNode, liveWon):
        pair = self.results.setdefault(mode, {}).setdefault(f"{oldNode}-{self.liveNode}", [0, 0])
        pair[1 if liveWon else 0] += 1

    # Refits every mode from the full history
    def refit(self):
        for mode, results in self.results.items():
            ratings, cov = bradleyterry.fit(results, self.liveNode + 1,
                                            self.anchors.get(mode, self.skill.initialRating),
                                            self.skill.priorGames)
            self.fits[mode] = ratings, cov
            self.curRatings[mode] = float(ratings[self.liveNode])

    # Games recorded for the current period
    def liveGames(self, mode):
        suffix = f"-{self.liveNode}"
        return sum(sum(wins) for key, wins in self.results.get(mode, {}).items() if key.endswith(suffix))

    def skillState(self):
        return {"liveNode": self.liveNode, "results": self.results, "anchors": self.anchors}

    # From a checkpoint's stats.json, before load() brings in the versions
    def loadSkillState(self, stats):
        self.curRatings = stats.get("skillRatings", {})
        history = stats.get("skillHistory")
        if history is None:
            # Online-Elo save: it has no results to fit, so only the scale carries over
            self.anchors = dict(self.curRatings)
            if self.curRatings:
                print("PolicyVersions: checkpoint predates Bradley-Terry ratings, starting a new "
                      "result history anchored at its live rating")
            return
        self.liveNode = history["liveNode"]
        self.results = history["results"]
        self.anchors = history["anchors"]

    @torch.no_grad()
    def runSkillMatches(self, report):
        skill, envSet, rng = self.skill, self.envSet, self.learner.rng
        old = None
        if self.continuation:
            cand, newTeam, totalSimTime = self.continuation
            # Identity, not ==: the dicts hold tensors, equality would raise on them
            if any(cand is v for v in self.versions):
                old = cand
            else:
                print(" > Continuation version left the pool, starting a fresh match")
        if old is None:
            # Only this run's own snapshots get rated: externals would make the live
            # agent's rating history depend on which extra models were configured,
            # and their obs may need a projection this match loop doesn't apply
            cands = [v for v in self.versions if not v.get("external")]
            if not cands:
                print(" > Only external opponents in the pool, skipping skill matches")
                return
            old = cands[int(rng.integers(len(cands)))]
            newTeam = int(rng.integers(2))
            totalSimTime = 0
            # A fresh pairing starts from clean kickoffs in every arena: reset()
            # only re-kicks arenas whose game ended, so mid-play states from the
            # previous match (another version, maybe the other side) would carry in.
            # Marking them truncated writes through the C++ view, like the
            # learner's staggered first episodes
            envSet.terminals[:] = 2
            envSet.reset()
            # Goals count per match: a continuation whose version left the pool
            # used to hand its goal count to the fresh match
            self.curGoals = 0
        self.continuation = None

        isNew = self.teams == newTeam
        newIdx, oldIdx = np.flatnonzero(isNew), np.flatnonzero(~isNew)
        sides = [(self.skillActor("live", self.ppo.models, len(newIdx)), newIdx),
                 (self.skillActor(old["id"], old["models"], len(oldIdx)), oldIdx)]
        print(f"Running skill matches (simTime={skill.simTime})...")
        matchStart = time.perf_counter()
        prevRatings = dict(self.curRatings)

        stepTime = self.learner.cfg.tickSkip / 120
        t = 0
        while t < skill.simTime and totalSimTime < skill.maxSimTime and self.curGoals < envSet.numGames:
            envSet.reset()
            obs, masks = envSet.obs, envSet.actionMasks
            # Graph replays (the eager forwards were launch-bound: ~2.5ms of a
            # ~2.6ms step at 16 arenas). Fancy indexing copies, so the views can be
            # read before stepFirstHalf
            inputs = [(actor, idx, obs[idx], masks[idx]) for actor, idx in sides]
            actions = np.empty(envSet.numPlayers, np.int32)
            if all(isinstance(actor, GraphedActor) for actor, _ in sides):
                # Both replays queued, then one sync, with the first half running meanwhile
                for actor, _, sideObs, sideMasks in inputs:
                    actor.launch(sideObs, sideMasks)
                envSet.stepFirstHalf()
                torch.cuda.current_stream().synchronize()
                for actor, idx, _, _ in inputs:
                    actions[idx] = actor.fetch()[0]
            else:
                envSet.stepFirstHalf()
                for actor, idx, sideObs, sideMasks in inputs:
                    actions[idx] = actor(sideObs, sideMasks)[0]
            envSet.stepSecondHalf(actions)

            # Only read the ball on the rare passes where a goal actually ended a
            # game (the same lazy pattern as recordOutcomes). GoalScoreCondition
            # is the skill envs' only non-truncation terminal (skillMakeEnv in versions.py;
            # its timeouts end games as terminal 2), so terminal==1 rows are
            # precisely the goalScored games - keep that in sync if the terminal
            # list ever grows
            goals = np.flatnonzero(envSet.terminals == 1)
            if len(goals):
                ballPos = envSet.getBallPos()
                for g in goals:
                    ballY = ballPos[g, 1]
                    concededTeam = 0 if ballY < 0 else 1
                    self.recordGoal(self.gameModes[g], old["node"], concededTeam != newTeam)
                    self.curGoals += 1

            t += stepTime
            totalSimTime += stepTime

        self.refit()
        for mode, rating in self.curRatings.items():
            delta = rating - prevRatings.get(mode, skill.initialRating)
            print(f" > {mode} = {rating:.2f} ({delta:+.2f})")
            report["Rating/" + mode] = rating
        print(f" > Skill matches took {time.perf_counter() - matchStart:.1f}s")

        if self.curGoals < envSet.numGames and totalSimTime < skill.maxSimTime:
            # Not enough goals yet, the same versions keep playing from here next time
            print(f" > Forcing continuation ({self.curGoals}/{envSet.numGames})")
            self.continuation = (old, newTeam, totalSimTime)
        else:
            self.curGoals = 0

    # Graph-captured actor for one side of the rating games. Old versions' graphs
    # are dropped once they're no longer the latest pairing (a capture is cheap
    # next to a match, a stale one would pin the version's weights)
    def skillActor(self, versionId, models, numPlayers):
        ppo = self.ppo
        key = (versionId, numPlayers, ppo.cfg.policyTemperature)
        actor = self.skillActors.get(key)
        if actor is None:
            if versionId != "live":
                for k in [k for k in self.skillActors if k[0] != "live"]:
                    del self.skillActors[k]
            actor = makeActorFor(StaticPolicy(models, ppo.device, ppo.useFP16, ppo.cfg.policyTemperature,
                                              self.skill.deterministic),
                                 numPlayers, self.envSet.obsSize, self.envSet.numActions)
            self.skillActors[key] = actor
        return actor
