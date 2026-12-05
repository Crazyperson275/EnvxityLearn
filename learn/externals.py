import json
import os
import shutil

from . import galactus
from .distill import makeObsAdapter
from .opponents import shortTs
from .paths import hashFiles
from .ppo import loadPPO


# PolicyVersions' external opponents: previously trained models and published exploiters
class ExternalsMixin:
    # Loads the previously trained models from cfg.externalOpponents (paths to a
    # models.pt or its checkpoint folder) as extra pool entries the
    # PastOpponentManager mixes into its PFSP sampling. Each keeps its own
    # architecture and obs size; a 1v1 model in a bigger env plays through the same
    # obs projection distillation uses (each player independently: self + the
    # opponent nearest the ball, no teammate awareness). Should point at frozen
    # checkpoints - a models.pt an active run is still writing changes its content
    # hash (and with it the attached stats) on every save
    #
    # kind="exploiter": published main-exploiter snapshots (learn/exploiter.py,
    # <checkpointFolder>/exploiters/<mainTs>/). Same external machinery (hash
    # identity, persisted stats, never pruned with the regular versions or rated),
    # plus an "exploiter" flag for PFSPConfig.exploiterFloor and pruneExploiters()
    def loadExternal(self, paths, kind="external"):
        envSet = self.learner.envSet
        playersPerGame = envSet.numPlayers // len(envSet.arenaPlayerStartIdx)
        envVersions = {"obs": envSet.obsVersion, "actionTable": envSet.actionTableHash}

        # PFSP stats tracked against previous externals, keyed by content hash
        savedStats = {}
        try:
            with open(os.path.join(self.folder, "external_stats.json")) as f:
                savedStats = json.load(f)
        except (OSError, json.JSONDecodeError):
            pass  # First run with externals, or a corrupt write: they start unmeasured

        for path in paths:
            if galactus.isGalactusFolder(path):
                self.loadGalactus(path, savedStats)
                continue
            file = os.path.join(path, "models.pt") if os.path.isdir(path) else path
            # Identity of an external opponent across restarts: the model file's content,
            # deliberately not its path, so moving/renaming a model keeps its tracked
            # win rate and the same model listed twice (or copied) is detected as one
            id = hashFiles(file)
            if any(v.get("external") and v["id"] == id for v in self.versions):
                print(f'ExternalOpponents: "{path}" is already in the pool, skipping')
                continue

            ppo = loadPPO(file, self.ppo.device, envSet.numActions,
                          envSet.obsQuerySize, envSet.obsTokenSize, envVersions,
                          label=f'External opponent "{path}"')

            # Only an exact obs match or a 1v1->bigger AdvancedObs projection can
            # play here: a model needing more inputs than the env provides (a 2v2
            # model in a 1v1 env) can't be fed, and there's no projection for
            # intermediate team sizes either (makeObsAdapter raises with the sizes)
            adapter = None
            if ppo.obsSize != envSet.obsSize:
                # (an EnvixityObsPadded model in an AdvancedObs env is the exception:
                # its obs is lifted from the env's)
                if ppo.obsSize > envSet.obsSize and not str(envSet.obsVersion).startswith("advancedobs:"):
                    raise RuntimeError(
                        f'External opponent "{path}" needs {ppo.obsSize} obs dims but the env '
                        f"provides {envSet.obsSize} - a larger-obs model can't play in this env")
                # Returns an adapter here (sizes differ) or raises: only 1v1 models
                # have a projection, anything else mismatches the layout math
                adapter = makeObsAdapter(envSet.obsSize, playersPerGame, ppo.obsSize,
                                         context="ExternalOpponents",
                                         studentObsVersion=envSet.obsVersion)
                if ppo.cfg.attention:
                    raise RuntimeError(
                        f'External opponent "{path}": cross-team-size projection '
                        "isn't supported for attention obs")

            # Checkpoint folders are timestep-named, which reads nicely as a label
            base = os.path.basename(os.path.dirname(file)) or os.path.splitext(os.path.basename(file))[0]
            name = shortTs(int(base)) if base.isdigit() else base
            exploiter = kind == "exploiter"
            if exploiter:
                # exploiters/<mainTs>[_n]: labelled by the main timestep it was trained against
                digits, _, suffix = base.partition("_")
                name = "X" + (shortTs(int(digits)) if digits.isdigit() else base) + (f"_{suffix}" if suffix else "")
            saved = savedStats.get(id, {})
            self.versions.append({
                "id": id, "models": {k: v for k, v in ppo.models.items() if k != "critic"},
                "winRate": saved.get("winRate"), "games": saved.get("games", 0),
                "external": True, "exploiter": exploiter, "path": os.path.dirname(file),
                "name": name, "obsSize": ppo.obsSize,
                "temperature": ppo.cfg.policyTemperature, "adapter": adapter})
            rate = ("unmeasured" if saved.get("winRate") is None
                    else f"agent win rate {saved['winRate']:.0%} over {saved['games']} games")
            print(f'{"Exploiters" if exploiter else "ExternalOpponents"}: loaded "{name}" from "{path}" '
                  f"(obs {ppo.obsSize}, {'projected' if adapter else 'direct'}, {rate})")

    # GalactusV2 (see galactus.py): an external with its own obs builder and decision
    # rate, so none of the obs checks or projections above apply
    def loadGalactus(self, path, savedStats):
        envSet = self.learner.envSet
        id = galactus.fileHash(path)
        if any(v.get("external") and v["id"] == id for v in self.versions):
            print(f'ExternalOpponents: "{path}" is already in the pool, skipping')
            return
        playersPerGame = envSet.numPlayers // len(envSet.arenaPlayerStartIdx)
        if envSet.numActions != galactus.NUM_ACTIONS or playersPerGame > 2 * galactus.MAX_TEAM_SIZE:
            raise RuntimeError(f"{galactus.NAME} needs LookupTableAction and at most "
                               f"{galactus.MAX_TEAM_SIZE}v{galactus.MAX_TEAM_SIZE}")
        galactus.timing(envSet.tickSkip, envSet.actionDelay)  # Fail at startup, not at deploy
        ppo = self.ppo
        deterministic = self.learner.cfg.galactusDeterministic
        saved = savedStats.get(id, {})
        self.versions.append({
            "id": id, "models": galactus.loadModels(path, ppo.device),
            "winRate": saved.get("winRate"), "games": saved.get("games", 0),
            "external": True, "exploiter": False, "path": path, "name": galactus.NAME,
            "obsSize": galactus.OBS_SIZE, "temperature": 1.0, "adapter": None,
            "galactus": True, "deterministic": deterministic})
        rate = ("unmeasured" if saved.get("winRate") is None
                else f"agent win rate {saved['winRate']:.0%} over {saved['games']} games")
        print(f'ExternalOpponents: loaded {galactus.NAME} from "{path}" '
              f"({'deterministic' if deterministic else 'sampled'} actions, {rate})")

    # Caps the published exploiters in the pool: retires the one the live agent
    # beats most (over >= minGames games), else the oldest; never the newest. The
    # retired folder moves to retiredFolder so a restart doesn't load it again
    def pruneExploiters(self, maxInPool, minGames, retiredFolder):
        if maxInPool <= 0:
            return
        while True:
            exploiters = [v for v in self.versions if v.get("exploiter")]
            if len(exploiters) <= maxInPool:
                return
            candidates = exploiters[:-1]  # Load order = publish order, newest last
            measured = [v for v in candidates if v["winRate"] is not None and v["games"] >= minGames]
            victim = max(measured, key=lambda v: v["winRate"]) if measured else candidates[0]
            rate = victim["winRate"]
            self.retireExploiter(victim, retiredFolder,
                                 f"pool full ({maxInPool})"
                                 + (f", agent win rate {rate:.0%} over {victim['games']} games" if victim in measured
                                    else ", oldest, none measured enough"))

    # Retire every exploiter the main agent now beats at >= retireWinRate over
    # >= minGames games (it has nothing left to teach). Returns how many were retired
    def retireBeaten(self, retireWinRate, minGames, retiredFolder):
        beaten = [v for v in self.versions if v.get("exploiter") and v["winRate"] is not None
                  and v["games"] >= minGames and v["winRate"] >= retireWinRate]
        for v in beaten:
            self.retireExploiter(v, retiredFolder,
                                 f"beaten, agent win rate {v['winRate']:.0%} over {v['games']} games")
        return len(beaten)

    def retireExploiter(self, victim, retiredFolder, why):
        self.versions = [v for v in self.versions if v is not victim]
        print(f"Exploiters: retiring {victim['name']} ({why})")
        try:
            os.makedirs(retiredFolder, exist_ok=True)
            target = os.path.join(retiredFolder, os.path.basename(victim["path"]))
            if os.path.exists(target):
                shutil.rmtree(target, ignore_errors=True)
            shutil.move(victim["path"], target)
        except OSError as e:
            print(f"Exploiters: couldn't move {victim['path']} to retired ({e!r}), it reloads next start")
