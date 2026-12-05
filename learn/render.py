import contextlib
import glob
import json
import os
import socket
import time

from .paths import projectFolder


renderAddress = ("127.0.0.1", 9273)  # RocketSimVis's default port


# Matches in timestep folders only, like checkpointDirs() (not best/ or emergency-*)
def timestepSaves(pattern):
    return [p for p in glob.glob(pattern) if os.path.basename(os.path.dirname(p)).isdigit()]


# Learner's render mode
class RenderMixin:
    # Plays the newest save in RocketSimVis, start RocketSimVis first. Saves in
    # cfg.checkpointFolder win; without any there, the newest from any build folder
    def render(self):
        cfg = self.cfg
        print("Press 'Q' to quit!")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        stepTime = cfg.tickSkip / 120 / cfg.renderTimeScale
        nextStep = time.perf_counter()
        checkSave = True
        episodeStep = 0
        ownFolder = cfg.checkpointFolder  # Loading a save below repoints cfg.checkpointFolder

        # Player labels for the reward panel, teams don't change mid-run
        team = self.envSet.getStats()["team"]
        counts = [0, 0]
        playerLabels = []
        for t in team:
            counts[t] += 1
            playerLabels.append(("Blue " if t == 0 else "Orange ") + str(counts[t] - 1))

        while True:
            # On start and after each goal or reset
            if checkSave:
                saves = []
                if ownFolder:
                    saves = timestepSaves(os.path.join(glob.escape(ownFolder), "*", "models.pt"))
                saves = saves or timestepSaves(os.path.join(projectFolder, "out", "build", "*", "checkpoints", "*", "models.pt"))
                try:
                    newest = os.path.dirname(max(saves, key=os.path.getmtime)) if saves else None
                except FileNotFoundError:
                    newest = None  # Training deleted an old save mid-check, looks again next reset
                if newest:
                    if newest != self.renderSave:
                        savedFolder = cfg.checkpointFolder
                        cfg.checkpointFolder = os.path.dirname(newest)
                        try:
                            with contextlib.redirect_stdout(None):
                                self.load()
                        except Exception as e:
                            # Pruned mid-read, truncated stats.json, mismatched model
                            # config...: keep the previous save playing and retry at
                            # the next reset instead of crashing the render loop
                            cfg.checkpointFolder = savedFolder
                            print(f"\nRender: failed to load \"{newest}\" ({e!r}), keeping the previous save")
                        else:
                            self.renderSave = newest
                            print(f"\rWatching: {self.totalTimesteps:,} steps", end="", flush=True)

            self.envSet.reset()
            obs, masks = self.envSet.obs.copy(), self.envSet.actionMasks.copy()
            self.envSet.stepFirstHalf()
            actions, _ = self.actor(obs, masks)
            self.envSet.stepSecondHalf(actions)
            checkSave = self.envSet.terminals[0] != 0

            packet = self.envSet.getRenderState(0)
            # Reward panel data: raw values from the last step + ground-truth totals.
            # Omitted entirely when the env has no rewards (an empty block would make
            # RocketSimVis auto-open the panel and index into an empty values list)
            viz = self.envSet.getRewardViz(0)
            if len(viz["names"]):
                packet["rewards"] = {
                    "names": list(viz["names"]),
                    "weights": [float(w) for w in viz["weights"]],
                    "zeroSum": list(viz["zeroSum"]),  # True where the reward is zero-sum mixed
                    "values": viz["values"].tolist(),  # [reward][player], the reward's own output
                    "valuesMixed": viz["valuesMixed"].tolist(),  # Same but with zero-sum mixing applied
                    "debug": viz["debug"],  # [reward] -> list of [name, value] pairs
                    "totals": self.envSet.rewards[:len(playerLabels)].tolist(),
                    "step": episodeStep,
                    "terminal": bool(checkSave),
                    "players": playerLabels,
                }
            sock.sendto(json.dumps(packet).encode(), renderAddress)

            if self.quitRequested():
                return

            episodeStep = 0 if checkSave else episodeStep + 1
            nextStep += stepTime
            time.sleep(max(0, nextStep - time.perf_counter()))
