import json
import os
import pickle
import shutil
import threading
import time
import traceback
import zipfile

import torch

from .paths import savedTeacherPath


# How long a crash-path save may take before teardown stops waiting for it
_EMERGENCY_SAVE_TIMEOUT_S = 30


# Written beside the target and renamed into place, so a crash mid-write (or a
# concurrent reader) never sees a half-written file
def atomicJson(data, path):
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=4)
    os.replace(path + ".tmp", path)


def atomicTorchSave(data, path):
    torch.save(data, path + ".tmp")
    os.replace(path + ".tmp", path)


# Learner's checkpoint saving and loading
class CheckpointMixin:
    def checkpointDirs(self):
        if not os.path.isdir(self.cfg.checkpointFolder):
            return []
        folder = self.cfg.checkpointFolder
        # Saves still being written have no models.pt yet
        return sorted(int(name) for name in os.listdir(folder) if name.isdigit() and os.path.exists(os.path.join(folder, name, "models.pt")))

    # What a models.pt holds: the PPO state plus the env identity it was trained on
    def modelState(self):
        state = self.ppo.state()
        state["envVersions"] = {"obs": self.envSet.obsVersion, "actionTable": self.envSet.actionTableHash}
        return state

    def save(self, folder=None, prune=True):
        if folder is None:
            self.lastSavedTimesteps = self.totalTimesteps
        folder = folder or os.path.join(self.cfg.checkpointFolder, str(self.totalTimesteps))
        print(f'Saving to folder "{folder}"...')
        os.makedirs(folder, exist_ok=True)
        stats = {
            "totalTimesteps": self.totalTimesteps, "totalIterations": self.totalIterations, "runId": self.runId,
            "runName": self.runName,
            "tickSkip": self.cfg.tickSkip, "actionDelay": self.cfg.actionDelay,
        }
        if self.returnStat:
            stats["returnStat"] = vars(self.returnStat)
        if self.versions:
            stats["skillRatings"] = self.versions.curRatings
            stats["skillHistory"] = self.versions.skillState()
            self.versions.save()
        if self.entropyController:
            stats["entropyController"] = self.entropyController.state()
        if self.rewardTuner:
            stats["rewardTuner"] = self.rewardTuner.state()
        if self.klController:
            stats["klController"] = self.klController.state()
        if self.earlyStop:
            stats["earlyStop"] = self.earlyStop.state()
        # Written only while the pull is armed: after a drop (teacher reload
        # failed) the key disappears, so restarts don't retry a broken path
        if self.teacherPull is not None:
            stats["teacherPull"] = {"path": savedTeacherPath(self.pullTeacherPath), "startTimesteps": self.pullAnchor}
        # Both files renamed into place: a crash mid-save can leave a folder missing
        # a file, but never a truncated one (the root cause of corrupt stats.jsons)
        atomicJson(stats, os.path.join(folder, "stats.json"))
        # Written last, so render mode never reads a save without its stats.
        # envVersions records the obs layout + action table identity this model was
        # trained on, so loading it as a teacher/external opponent against a
        # different environment is a startup error instead of silent garbage
        atomicTorchSave(self.modelState(), os.path.join(folder, "models.pt"))

        if prune and self.cfg.checkpointsToKeep > 0:  # 0 and -1 both mean keep all
            for ts in self.checkpointDirs()[:-self.cfg.checkpointsToKeep]:
                try:
                    shutil.rmtree(os.path.join(self.cfg.checkpointFolder, str(ts)))
                except OSError as e:
                    # Windows: a file held open (render mode reading it) can't be
                    # deleted - warn and retry at the next save instead of dying
                    print(f"Learner: couldn't prune old checkpoint {ts} ({e!r}), will retry next save")
        print(" > Done.")

    # Crash-path save: a distinct folder (non-digit name, so checkpointDirs() and
    # normal pruning never see it), time-bounded so a hung save can't stall
    # teardown, and capped so a crash loop can't fill the disk. Files land through
    # save()'s atomic writes, so an abandoned attempt is missing-file at worst
    def emergencySave(self):
        if not self.cfg.checkpointFolder:
            return
        exploiting = self.exploiting
        if exploiting:
            # The live weights are the exploiter's: never write them as a main
            # checkpoint. The phase's starting main checkpoint is already on disk
            folder = self.exploiter.currentFolder
            print(f"Learner: crash during an exploiter phase, attempting to save its progress to \"{folder}\"...")
        else:
            folder = os.path.join(self.cfg.checkpointFolder, f"emergency-{int(time.time())}")
            print(f"Learner: crash detected, attempting emergency save to \"{folder}\"...")

        def run():
            try:
                if exploiting:
                    self.exploiter.saveProgress()
                else:
                    self.save(folder, prune=False)
            except Exception:
                print("Learner: emergency save failed:\n" + traceback.format_exc())

        # Daemon + join: the timeout can actually be honored because nothing has
        # to interrupt the save thread, only stop waiting for it
        saveThread = threading.Thread(target=run, daemon=True)
        saveThread.start()
        saveThread.join(timeout=_EMERGENCY_SAVE_TIMEOUT_S)
        if saveThread.is_alive():
            print(f"Learner: emergency save to \"{folder}\" didn't finish in "
                  f"{_EMERGENCY_SAVE_TIMEOUT_S}s, abandoning it "
                  "(the folder may be incomplete - check it before relying on it)")

        # Cap: keep the 3 newest emergency saves
        try:
            emergencies = sorted(name for name in os.listdir(self.cfg.checkpointFolder)
                                 if name.startswith("emergency-"))
            for old in emergencies[:-3]:
                shutil.rmtree(os.path.join(self.cfg.checkpointFolder, old))
        except OSError as e:
            print(f"Learner: couldn't prune old emergency saves ({e!r})")

    # Moves a corrupt checkpoint folder out of checkpointDirs()'s view (non-digit
    # suffix), so it can't be picked again or collide with a future save at the
    # same timestep
    def quarantineCheckpoint(self, folder):
        target = folder + "-corrupt"
        n = 1
        while os.path.exists(target):
            target = f"{folder}-corrupt{n}"
            n += 1
        try:
            os.rename(folder, target)
            print(f" > Corrupt checkpoint moved to \"{target}\"")
        except OSError as e:
            print(f" > Checkpoint \"{folder}\" is corrupt and couldn't be moved ({e!r}), skipping it")

    def load(self):
        print(f'Loading most recent checkpoint in "{self.cfg.checkpointFolder}"...')
        saved = self.checkpointDirs()
        if not saved:
            if not self.cfg.renderMode:
                print(" > No checkpoints found, starting new model.")
            return
        # Newest first: a corrupt newest save is quarantined and the next-oldest
        # loads instead (counters restore from it, i.e. slightly earlier progress).
        # Model-config mismatches still raise: falling back to an older
        # architecture silently would be worse than failing
        for ts in reversed(saved):
            folder = os.path.join(self.cfg.checkpointFolder, str(ts))
            print(f' > Loading checkpoint "{folder}"...')
            # Both files are read fully before anything is applied, so a corrupt
            # checkpoint can't leave the learner half-restored
            try:
                # weights_only=False: these are this project's own checkpoints,
                # written by save() - torch's default (True since 2.6) would
                # quarantine valid saves the moment state() ever gains a
                # non-allowlisted object. cpu first, load_state_dict copies to the
                # model's device (and deserialization can't hit device OOM here)
                state = torch.load(os.path.join(folder, "models.pt"),
                                   map_location="cpu", weights_only=False)
            except torch.cuda.OutOfMemoryError:
                raise  # Transient - never quarantine a good checkpoint over it
            except (pickle.UnpicklingError, RuntimeError, EOFError, zipfile.BadZipFile) as e:
                # torch's corrupt-file signatures. The type and message go to the
                # log so a wrongly-quarantined checkpoint is diagnosable (quarantine
                # renames, it doesn't delete). IO errors (locked files etc.)
                # intentionally propagate uncaught instead of renaming good files
                print(f" > models.pt is unreadable ({type(e).__name__}: {e}), quarantining")
                self.quarantineCheckpoint(folder)
                continue
            try:
                with open(os.path.join(folder, "stats.json")) as f:
                    stats = json.load(f)
                totalTimesteps = stats["totalTimesteps"]
                totalIterations = stats["totalIterations"]
                runId = stats["runId"]
            except (json.JSONDecodeError, KeyError, FileNotFoundError):
                self.quarantineCheckpoint(folder)
                continue
            # Only applied once loadState succeeded: a config-mismatch raise here
            # leaves the counters untouched, i.e. a clean fresh start
            self.ppo.loadState(state)
            self.totalTimesteps = totalTimesteps
            self.totalIterations = totalIterations
            self.runId = runId
            # Saves from before runName was stored all used the default name
            self.runName = stats.get("runName", type(self.cfg).metricsRunName)
            self.loadedCheckpoint = True  # Suppresses the transferFrom distillation
            if self.returnStat and "returnStat" in stats:
                vars(self.returnStat).update(stats["returnStat"])
            if self.versions:
                self.versions.loadSkillState(stats)
            if self.rewardTuner and "rewardTuner" in stats:
                self.rewardTuner.loadState(stats["rewardTuner"])
            if self.entropyController and "entropyController" in stats:
                self.entropyController.loadState(stats["entropyController"])
            if self.klController and "klController" in stats:
                self.klController.loadState(stats["klController"])
            if self.earlyStop:
                self.savedEarlyStop = stats.get("earlyStop")  # Applied once the pool is rebuilt
            self._loadTeacherPull(stats)
            print(" > Done.")
            return
        if not self.cfg.renderMode:
            print(" > No loadable checkpoint found, starting new model.")
