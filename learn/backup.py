# Self-contained backups of a run: the checkpoint plus everything needed to know
# (and recreate) the setup that trained it.
#
#   <backupFolder>/<date>-<time>_<timesteps>[_auto]/
#       checkpoints/<timesteps>/   models.pt + stats.json
#       checkpoints/policy_versions, exploiters, best   (when present)
#       source/                    main.py and sim/rewards as they were at startup
#       config.json                every LearnerConfig value, rewards and env setup
#
# checkpoints/ has the normal checkpoint folder layout, so restoring is copying it back
import dataclasses
import inspect
import json
import os
import shutil
import time

projectFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXTRA_FOLDERS = ("policy_versions", "exploiters", "best")
_AUTO_SUFFIX = "_auto"


def _className(obj):
    return None if obj is None else type(obj).__name__


class Backups:
    # Made at learner startup: the sources and the env setup are read right away, so a
    # main.py edited while training runs doesn't end up labelling the older run
    def __init__(self, makeEnv, env, rewardNames):
        self.sources = {}  # Path inside source/ : file contents
        mainFile = inspect.getsourcefile(makeEnv)
        if mainFile and os.path.isfile(mainFile):
            self._read(mainFile, os.path.basename(mainFile))
        rewardFolder = os.path.join(projectFolder, "sim", "rewards")
        if os.path.isdir(rewardFolder):  # Headers aren't uploaded to every machine
            for name in sorted(os.listdir(rewardFolder)):
                self._read(os.path.join(rewardFolder, name), os.path.join("rewards", name))

        # The first game's setup. Constructor arguments aren't readable from the C++
        # objects, those are in source/main.py
        self.rewards = [{"name": name, "type": type(reward).__name__, "weight": weight}
                        for name, (reward, weight) in zip(rewardNames, env.rewards)]
        self.env = {
            "playersPerTeam": env.playersPerTeam,
            "gameMode": str(env.gameMode),
            "terminals": [_className(t) for t in env.terminals],
            "obsBuilder": _className(env.obsBuilder),
            "actionParser": _className(env.actionParser),
            "mutator": _className(env.mutator),
        }

    def _read(self, path, target):
        with open(path, "rb") as f:
            self.sources[target] = f.read()

    # Writes one backup and returns its folder. The newest save of totalTimesteps must
    # already be on disk
    def write(self, cfg, checkpointFolder, backupFolder, totalTimesteps, rewardWeights, auto):
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{totalTimesteps}" + (_AUTO_SUFFIX if auto else "")
        folder = os.path.join(backupFolder, name)
        n = 1
        while os.path.exists(folder):
            n += 1
            folder = os.path.join(backupFolder, f"{n}-{name}")
        # Built under a .tmp name, so a folder without it is always complete
        tmp = folder + ".tmp"
        try:
            checkpoints = os.path.join(tmp, "checkpoints")
            ignore = shutil.ignore_patterns("*.tmp")
            shutil.copytree(os.path.join(checkpointFolder, str(totalTimesteps)),
                            os.path.join(checkpoints, str(totalTimesteps)), ignore=ignore)
            for extra in EXTRA_FOLDERS:
                source = os.path.join(checkpointFolder, extra)
                if os.path.isdir(source):
                    shutil.copytree(source, os.path.join(checkpoints, extra), ignore=ignore)

            for target, contents in self.sources.items():
                path = os.path.join(tmp, "source", target)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(contents)

            # Scheduled rewards have moved on from the weight makeEnv set
            rewards = [dict(r, currentWeight=rewardWeights.get(i, r["weight"]))
                       for i, r in enumerate(self.rewards)]
            with open(os.path.join(tmp, "config.json"), "w") as f:
                json.dump({"totalTimesteps": totalTimesteps, "learnerConfig": dataclasses.asdict(cfg),
                           "rewards": rewards, "env": self.env}, f, indent=4, default=repr)
            os.rename(tmp, folder)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return folder


# Removes the oldest automatic backups past `keep` (<= 0 keeps all). Manual ones stay
def pruneAutoBackups(backupFolder, keep):
    if keep <= 0:
        return
    autos = [os.path.join(backupFolder, name) for name in os.listdir(backupFolder)
             if name.endswith(_AUTO_SUFFIX)]
    autos.sort(key=os.path.getmtime)
    for old in autos[:-keep]:
        try:
            shutil.rmtree(old)
        except OSError as e:
            print(f"Backup: couldn't remove old backup \"{old}\" ({e!r})")
