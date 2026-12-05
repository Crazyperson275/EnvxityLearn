import contextlib
import time

import numpy as np
import torch

import sim
from .ppo import GraphedActor, policyProbs


# Learner's collection side: stepping the envs and turning finished episodes into batches
class CollectMixin:
    def collect(self, report, actor=None, stream=None, stopEvent=None, actorLock=None, actorModels=None):
        cfg, envSet, steps = self.cfg, self.envSet, self.steps
        actor = actor if actor is not None else self.actor
        actorModels = actorModels if actorModels is not None else self.ppo.models
        checkEvery = cfg.checkBehaviourLogProbs
        batched = cfg.batchActorSync and isinstance(actor, GraphedActor)
        # Per-phase wall times (Timing/Collect ...), sent to wandb only
        tm = dict.fromkeys(("Reset", "Obs Copy", "Main Infer", "Opp Infer", "Second Half",
                            "Callbacks", "Bookkeeping", "Opp Refresh"), 0.0)
        completed = numSteps = 0
        tuneSums = 0

        while completed < cfg.ppo.timestepsPerIteration:
            if stopEvent is not None and stopEvent.is_set():
                return 0

            # A new past-opponent version needs a CUDA graph capture, which must not
            # race this thread's own replays - rebuild between passes, on this thread
            if self.opponents is not None and self.opponents.refreshDue:
                t = time.perf_counter()
                self.opponents.refreshDue = False
                # Under the collector's stream, so the new graphs take its priority
                # (they're captured on a private stream, see GraphedActor)
                with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
                    self.opponents.refresh(report)
                tm["Opp Refresh"] += time.perf_counter() - t

            t0 = time.perf_counter()
            envSet.reset()
            t1 = time.perf_counter()

            # Finiteness is checked in C++ while the obs are built (obsFinite), the
            # old np.isfinite scan over the whole obs buffer was ~0.2ms per pass
            if not envSet.obsFinite.all():
                raise RuntimeError("Obs builder produced a NaN/inf value")
            obs, masks = self._keepStep()
            t2 = time.perf_counter()
            tm["Reset"] += t1 - t0
            tm["Obs Copy"] += t2 - t1

            units = self.opponents.inferUnits if self.opponents is not None else ()
            # On the collector's own stream in overlap mode, so replays never queue
            # behind the learner's kernels on the default stream
            streamCtx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
            with streamCtx:
                # The learner thread publishes new snapshot weights onto this same
                # stream; the lock keeps its copies from interleaving with this
                # replay's launches, so a pass never runs on a half-copied weight set
                with actorLock if actorLock is not None else contextlib.nullcontext():
                    if batched:
                        # Every graphed actor's replay queued back to back, then ONE
                        # sync: a round trip per actor each waited out whatever
                        # learner kernel was running (cfg.batchActorSync)
                        actor.launch(obs, masks)
                        launched = [u for u in units if hasattr(u.actor, "launch")]
                        for u in launched:
                            u.actor.launch(obs[u.playerIdx], masks[u.playerIdx])
                        # The first half (the old actions, actionDelay ticks) runs while the
                        # GPU does. Both branches call it exactly once, EnvSet checks that
                        envSet.stepFirstHalf()
                        torch.cuda.current_stream().synchronize()
                        actions, logProbs = actor.fetch()
                    else:
                        envSet.stepFirstHalf()
                        actions, logProbs = actor(obs if isinstance(actor, GraphedActor) else envSet.obs, masks)
                        launched = ()
                    t3 = time.perf_counter()
                    # Still under the lock: no publish can land between the replay
                    # and the re-derivation, so both see the same weights
                    if checkEvery > 0 and numSteps % checkEvery == 0:
                        self._checkBehaviourLogProbs(report, actorModels, obs, masks, actions, logProbs)
                # Orange players in past-opponent games act with their group's version
                for u in units:
                    if u in launched:
                        oppActions, oppLogProbs = u.actor.fetch()
                    else:
                        unitObs = obs if isinstance(u.actor, GraphedActor) else envSet.obs
                        oppActions, oppLogProbs = u.actor(unitObs[u.playerIdx], masks[u.playerIdx])
                    if checkEvery > 0 and numSteps % checkEvery == 0:
                        self._checkOpponentLogProbs(report, u, obs, masks, oppActions, oppLogProbs)
                    actions[u.outIdx] = oppActions[u.rows]
                    logProbs[u.outIdx] = oppLogProbs[u.rows]
            t4 = time.perf_counter()
            tm["Main Infer"] += t3 - t2
            tm["Opp Infer"] += t4 - t3

            envSet.stepSecondHalf(actions)
            t5 = time.perf_counter()
            tm["Second Half"] += t5 - t4

            # Opponent win-rate data from the games that just ended: goals decide a
            # winner by ball position, truncations count as draws where the manager
            # tracks them (the exploiter phase does). Recorded BEFORE the stagger cuts
            # below, so those artificial truncations never count as draws. getStats
            # is only paid when something actually ended
            if self.opponents is not None and self.opponents.groups \
                    and np.any(envSet.terminals[self.opponents.gameIdx] != 0):
                self.opponents.recordOutcomes(envSet, report)

            # Truncate first episodes at their staggered phases (writes through the
            # C++ view, so reset() re-randomizes the arena on the next loop pass)
            if self.staggerSchedule is not None:
                self.staggerStep += 1
                for game in self.staggerSchedule.pop(self.staggerStep, ()):
                    if envSet.terminals[game] == 0:
                        envSet.terminals[game] = 2
                if not self.staggerSchedule:
                    self.staggerSchedule = None

            if self.stepCallback and self.collectRng.random() <= 0.125:  # Metrics only, sampled like the reward metrics
                self.stepCallback(envSet, report)
            if cfg.addRewardsToMetrics and self.collectRng.integers(cfg.rewardSampleRandInterval) == 0:
                self.addRewardMetrics(report)
            if self.rewardTuner:  # Every step and game: dashes are far too rare to sample
                tuneSums = tuneSums + np.asarray(self.rewardTuner.sample(envSet.getLastRewards()))
            t6 = time.perf_counter()
            tm["Callbacks"] += t6 - t5

            terminals = envSet.terminals[self.playerGame].astype(np.int8)
            self.epLen += 1
            terminals[(terminals == 0) & (self.epLen >= self.maxEpisodeLength)] = 2  # Too long, truncate (no reset)

            absStep = self.stepBase + len(steps["obs"])
            for p in np.flatnonzero((terminals == 2) & self.trainMask):
                self.truncNextObs[(absStep, p)] = envSet.obs[p].copy()

            ended = terminals != 0
            # Only trainable players' steps count toward the iteration (the rest get dropped)
            completed += self.epLen[ended & self.trainMask].sum()
            self.epLen[ended] = 0

            steps["obs"].append(obs)
            steps["masks"].append(masks)
            steps["actions"].append(actions)
            steps["logProbs"].append(logProbs)
            steps["rewards"].append(envSet.rewards.copy())
            steps["terminals"].append(terminals)
            numSteps += 1
            tm["Bookkeeping"] += time.perf_counter() - t6

        # Same meaning as before the per-phase split: actor calls / env calls
        report["Inference Time"] = tm["Main Infer"] + tm["Opp Infer"]
        report["Env Step Time"] = tm["Reset"] + tm["Second Half"]
        for name, val in tm.items():
            report["Timing/Collect " + name] = val
        if self.rewardTuner:
            self.rewardTuner.record(report, tuneSums, numSteps)
        return numSteps * int(self.trainMask.sum())

    # _keep() for the observations and masks, the obs rounded to fp16 on the way if collectHalf
    def _keepStep(self):
        envSet = self.envSet
        if not self.collectHalf:
            return self._keep("obs", envSet.obs), self._keep("masks", envSet.actionMasks)
        spare = self.spare["obs"]
        obs = spare.pop() if spare else np.empty(envSet.obs.shape, np.float16)
        spare = self.spare["masks"]
        masks = spare.pop() if spare else np.empty_like(envSet.actionMasks)
        envSet.copyStep(obs, masks)
        return obs, masks

    # A copy of an env view that lives in self.steps[key] until takeEpisodes() is done with it
    def _keep(self, key, view):
        spare = self.spare[key]
        buf = spare.pop() if spare else np.empty_like(view)
        np.copyto(buf, view)
        return buf

    # LearnerConfig.checkBehaviourLogProbs: the log probs the actor stored must be
    # the ones the acting weights give for the sampled actions (training's ratio and
    # clip are measured against them). Eager recompute on a few trainable players
    @torch.no_grad()
    def _checkBehaviourLogProbs(self, report, models, obs, masks, actions, logProbs):
        rows = np.flatnonzero(self.trainMask)
        rows = self.collectRng.choice(rows, size=min(256, len(rows)), replace=False)
        dev = self.device
        with torch.autocast("cuda", enabled=self.ppo.useFP16 and dev.type == "cuda"):
            probs = policyProbs(models, torch.from_numpy(obs[rows]).to(dev),
                                torch.from_numpy(masks[rows]).to(dev).bool(), self.ppo.cfg.policyTemperature)
        taken = torch.from_numpy(actions[rows].astype(np.int64)).to(dev).unsqueeze(-1)
        ref = probs.float().log().gather(-1, taken).flatten().cpu().numpy()
        err = np.abs(ref - logProbs[rows])
        report.addAvg("Debug/Behaviour LogProb Err", float(err.mean()))
        if not np.isfinite(err).all() or err.max() > 0.05 or err.mean() > 5e-3:
            raise RuntimeError(f"Stored behaviour log probs don't match the acting weights: "
                               f"mean |err| {err.mean():.3g}, max {err.max():.3g}")

    # Same check for the past-opponent actors: every version's players must get that
    # version's log probs back (the batched launch/fetch in collect(), and the slices of
    # a stacked actor). Externals behind an obs adapter have no members, they're skipped
    @torch.no_grad()
    def _checkOpponentLogProbs(self, report, unit, obs, masks, actions, logProbs):
        if not isinstance(unit.actor, GraphedActor) or logProbs is None:
            return
        dev = self.device
        for versionId, policy, span in unit.members:
            rows = np.arange(span.start, span.stop)
            rows = self.collectRng.choice(rows, size=min(64, len(rows)), replace=False)
            players = unit.playerIdx[rows]
            with torch.autocast("cuda", enabled=policy.useFP16 and dev.type == "cuda"):
                probs = policyProbs(policy.models, torch.from_numpy(obs[players]).to(dev),
                                    torch.from_numpy(masks[players]).to(dev).bool(), policy.temperature)
            taken = torch.from_numpy(actions[rows].astype(np.int64)).to(dev).unsqueeze(-1)
            ref = probs.float().log().gather(-1, taken).flatten().cpu().numpy()
            err = np.abs(ref - logProbs[rows])
            report.addAvg("Debug/Opponent LogProb Err", float(err.mean()))
            if not np.isfinite(err).all() or err.max() > 0.05 or err.mean() > 5e-3:
                raise RuntimeError(f"Opponent {versionId} log probs don't match its weights: "
                                   f"mean |err| {err.mean():.3g}, max {err.max():.3g}")

    def addRewardMetrics(self, report):
        lastRewards = self.envSet.getLastRewards()
        games = self.collectRng.integers(len(lastRewards), size=min(len(lastRewards), self.cfg.maxRewardSamples))
        for name, val in zip(self.envSet.rewardNames, lastRewards[games].mean(0)):
            report.addAvg("Rewards/" + name, val)

    # The finished episodes as one flat batch
    def takeEpisodes(self):
        return self._planEpisodes()()

    # Same, but the batch is built on the gather worker and a future is returned. The
    # bookkeeping is already done on return, so collect() can carry on right away
    def takeEpisodesAsync(self):
        # Drop finished gathers before planning: a future holds its batch's pinned
        # buffers, which this batch's allocation should be able to reuse. Failed ones
        # stay listed, so drainGathers() raises even if nobody read them
        self.gatherFutures = [f for f in self.gatherFutures if not f.done() or f.exception()]
        future = self.gatherExecutor.submit(self._planEpisodes())
        self.gatherFutures.append(future)
        return future

    # Waits for every outstanding gather and raises its error. Only with no collector
    # thread running
    def drainGathers(self):
        futures, self.gatherFutures = self.gatherFutures, []
        for future in futures:
            future.result()

    # Works out which steps belong in the batch and advances the bookkeeping. Returns
    # the function that builds the batch (and must run before the next one's). Only the
    # bookkeeping happens here: the rest runs on the gather worker in takeEpisodesAsync
    def _planEpisodes(self):
        steps = self.steps
        terminals = np.stack(steps["terminals"])
        numSteps, numPlayers = terminals.shape

        hasTerm = terminals != 0
        lastTerm = numSteps - 1 - np.argmax(hasTerm[::-1], axis=0)
        lastTerm[~hasTerm.any(0)] = -1
        # Snapshots: collect() moves these on while the batch is being built
        epStart, stepBase = self.epStart.copy(), self.stepBase
        # Past-opponent players (trainMask False) don't get gathered
        counts = np.where((lastTerm >= epStart) & self.trainMask, lastTerm - epStart + 1, 0)

        # Masked players don't get gathered, but their bookkeeping still advances, or
        # their stuck epStart would pin cut at 0 and nothing would ever be freed
        newStart = np.where(lastTerm >= epStart, lastTerm + 1, epStart)
        cut = newStart.min()
        # The copy below reads these lists, whatever happens to self.steps meanwhile
        sources = {key: vals[:] for key, vals in steps.items()}
        for vals in steps.values():
            del vals[:cut]
        self.epStart = newStart - cut
        self.stepBase += cut

        def gather():
            # Rows are ordered by player, then step: player p's rows start at first[p]
            total = counts.sum()
            first = np.cumsum(counts) - counts
            playerIdx = np.repeat(np.arange(numPlayers, dtype=np.int64), counts)
            stepIdx = np.arange(total) + np.repeat(epStart - first, counts)
            # The same rows listed step by step (order), step t's at bounds[t]:bounds[t + 1]
            grid = np.arange(numSteps)[:, None]
            covered = (grid >= epStart) & (grid < epStart + counts)
            t, p = np.nonzero(covered)
            order = ((first - epStart)[p] + t).astype(np.int64, copy=False)
            bounds = np.zeros(numSteps + 1, np.int64)
            np.cumsum(covered.sum(1), out=bounds[1:])
            active = np.flatnonzero(np.diff(bounds))

            exp = {}
            for key, vals in sources.items():
                shape = (total,) + vals[0].shape[1:]
                # Keys destined for the GPU land in fresh pinned buffers (torch's caching
                # host allocator reuses the blocks, and tracks pending async copies, so
                # this is cheap and safe even while the previous batch is still uploading)
                if self.pinExp and key in self.uploadKeys:
                    dtype = torch.float16 if key == "obs" and self.obsHalf else torch.from_numpy(vals[0]).dtype
                    exp[key] = torch.empty(shape, dtype=dtype, pin_memory=True)
                else:
                    exp[key] = np.empty(shape, vals[0].dtype)

            truncRows = np.flatnonzero(terminals[stepIdx, playerIdx] == 2)
            # collect() only ever adds later keys to this dict meanwhile
            exp["truncNextObs"] = np.array(
                [self.truncNextObs.pop((stepBase + stepIdx[r], playerIdx[r])) for r in truncRows], np.float32
            ).reshape(len(truncRows), self.envSet.obsSize)
            exp["truncRows"] = truncRows

            for key, vals in sources.items():
                out = exp[key]
                if isinstance(out, torch.Tensor):
                    out = out.numpy()
                if out.ndim > 1:
                    # Converts to fp16 where the steps are fp32 and the buffer fp16, GIL released
                    sim.gatherRows(vals, order, bounds, playerIdx, out, self.gatherThreads)
                else:
                    for step in active:
                        rows = order[bounds[step]:bounds[step + 1]]
                        out[rows] = vals[step][playerIdx[rows]]
            # Everything is copied out, so these buffers are free again. Only now:
            # collect() may be running, and would overwrite them
            for key, spare in self.spare.items():
                spare.extend(sources[key][:cut])
            return exp

        return gather

    # Restarts every game from a fresh state and drops all carried-over partial
    # episodes: an exploiter phase switch changes who controls which player, so
    # data from the old regime must never reach the next training batch. No
    # collector thread may be running
    def resetAllGames(self):
        self.envSet.terminals[:] = 2  # Truncated: the next reset() re-randomizes every arena
        self.dropPartialEpisodes()
        self.restagger()

    # Forgets the steps of unfinished episodes
    def dropPartialEpisodes(self):
        for vals in self.steps.values():
            vals.clear()
        self.stepBase = 0
        self.epStart[:] = 0
        self.epLen[:] = 0
        self.truncNextObs.clear()

    # Random first-episode truncation step per game (see Learner.__init__)
    def restagger(self):
        self.staggerStep = 0
        self.staggerSchedule = None
        if self.cfg.staggerFirstEpisodes:
            self.staggerSchedule = {}
            numGames = len(self.envSet.arenaPlayerStartIdx)
            for game, phase in enumerate(self.rng.integers(1, self.maxEpisodeLength + 1, numGames)):
                self.staggerSchedule.setdefault(int(phase), []).append(game)
