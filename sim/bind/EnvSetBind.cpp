#include "Common.h"
#include "../Gather.h"
#include <cstring>
#include <string>
#include <unordered_set>

template <typename T>
static T* GetObj(nb::handle env, const char* name) {
	nb::object obj = env.attr(name);
	if (obj.is_none())
		RG_ERR_CLOSE("Env." << name << " was not set");
	return nb::cast<T*>(obj);
}

// The current obs (rounded to fp16) and action masks, copied out on the env pool.
// Keeps the GIL: the copy is far shorter than the wait to get it back from the learner thread
static void CopyStep(
	PyEnvSet& e,
	nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu> obsOut,
	nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> masksOut) {

	auto& obs = e.state.obs;
	auto& masks = e.state.actionMasks;
	if (obsOut.dtype().code != (uint8_t)nb::dlpack::dtype_code::Float || obsOut.dtype().bits != 16 ||
		obsOut.shape(0) != obs.size[0] || obsOut.shape(1) != obs.size[1])
		RG_ERR_CLOSE("copyStep(): obsOut must be fp16 and shaped like obs");
	if (masksOut.shape(0) != masks.size[0] || masksOut.shape(1) != masks.size[1])
		RG_ERR_CLOSE("copyStep(): masksOut must be shaped like actionMasks");
	if (e.firstHalfPending)
		RG_ERR_CLOSE("copyStep() called between stepFirstHalf() and stepSecondHalf()");

	uint16_t* pObs = (uint16_t*)obsOut.data();
	uint8_t* pMasks = masksOut.data();
	// A few big chunks, waking every env thread would cost more than it saves
	constexpr int CHUNKS = 8;
	e.pool->StartBatchedJobs([&](int i) {
		size_t from = obs.data.size() * i / CHUNKS, to = obs.data.size() * (i + 1) / CHUNKS;
		RLGC::Gather::ToHalf(obs.data.data() + from, pObs + from, to - from);
		from = masks.data.size() * i / CHUNKS, to = masks.data.size() * (i + 1) / CHUNKS;
		memcpy(pMasks + from, masks.data.data() + from, to - from);
	}, CHUNKS, false);
}

static PyEnvSet* MakeEnvSet(nb::list envList, int tickSkip, int actionDelay, bool saveRewards, int ballPredTicks, bool vizRewards, int numThreads) {
	std::vector<nb::object> envs;
	std::vector<EnvCreateResult> results;
	std::unordered_set<void*> used; // Each game needs its own objects, they keep state

	auto fnUse = [&](void* ptr) {
		if (!used.insert(ptr).second)
			RG_ERR_CLOSE("Two games share a reward/obs builder/mutator etc, each game needs its own (make them inside makeEnv)");
	};

	int numGames = envList.size();
	for (nb::handle envHandle : envList) {
		nb::object env = nb::borrow(envHandle);

		EnvCreateResult result = {};
		result.arena = Arena::Create(nb::cast<GameMode>(env.attr("gameMode")));
		int playersPerTeam = nb::cast<int>(env.attr("playersPerTeam"));
		for (int j = 0; j < playersPerTeam; j++) {
			result.arena->AddCar(Team::BLUE);
			result.arena->AddCar(Team::ORANGE);
		}

		for (nb::handle item : env.attr("rewards")) {
			auto pair = nb::cast<std::pair<Reward*, float>>(item);
			fnUse(pair.first);
			result.rewards.push_back(WeightedReward(pair.first, pair.second));
		}
		for (nb::handle item : env.attr("terminals")) {
			result.terminalConditions.push_back(nb::cast<TerminalCondition*>(item));
			fnUse(result.terminalConditions.back());
		}

		result.obsBuilder = GetObj<ObsBuilder>(env, "obsBuilder");
		result.actionParser = GetObj<ActionParser>(env, "actionParser");
		result.stateMutator = GetObj<StateMutator>(env, "mutator");
		fnUse(result.obsBuilder);
		fnUse(result.actionParser);
		fnUse(result.stateMutator);

		envs.push_back(env);
		results.push_back(result);
	}

	EnvSetConfig config = {};
	config.envCreateFn = [results](int idx) { return results[idx]; };
	config.numArenas = numGames;
	config.tickSkip = tickSkip;
	config.actionDelay = actionDelay;
	config.saveRewards = saveRewards;
	config.ballPredTicks = ballPredTicks;
	config.vizRewards = vizRewards;
	config.numThreads = numThreads;

	PyEnvSet* envSet;
	{
		nb::gil_scoped_release release;
		envSet = new PyEnvSet(config);
	}
	envSet->envs = std::move(envs);
	return envSet;
}

void BindEnvSet(nb::module_& m) {
	nb::class_<PyEnvSet>(m, "EnvSet")
		.def(nb::new_(&MakeEnvSet), "envs"_a, "tickSkip"_a = 8, "actionDelay"_a = 7, "saveRewards"_a = true, "ballPredTicks"_a = 0, "vizRewards"_a = false, "numThreads"_a = 0)
		.def_prop_ro("tickSkip", [](PyEnvSet& e) { return e.config.tickSkip; })
		.def_prop_ro("actionDelay", [](PyEnvSet& e) { return e.config.actionDelay; })
		.def("reset", &EnvSet::Reset, nb::call_guard<nb::gil_scoped_release>())
		.def("stepFirstHalf", [](PyEnvSet& e) { e.StepFirstHalf(true); }, nb::call_guard<nb::gil_scoped_release>())
		.def("stepSecondHalf", [](PyEnvSet& e, nb::ndarray<int, nb::ndim<1>, nb::c_contig, nb::device::cpu> actions) {
			if (actions.shape(0) != e.state.numPlayers)
				RG_ERR_CLOSE("stepSecondHalf(): got " << actions.shape(0) << " actions for " << e.state.numPlayers << " players");
			// Values are validated here because ParseAction runs on pool threads,
			// whose exceptions can't propagate back to Python. All parsers share the
			// action count - actionMasks is sized from parser 0 at construction
			int maxAction = e.actionParsers[0]->GetActionAmount();
			for (size_t i = 0; i < actions.shape(0); i++) {
				int idx = actions.data()[i];
				if (idx < 0 || idx >= maxAction)
					RG_ERR_CLOSE("stepSecondHalf(): action index " << idx << " is out of range (have " << maxAction << ")");
			}
			IList actionList(actions.data(), actions.data() + actions.shape(0));
			nb::gil_scoped_release release;
			e.Sync();
			e.StepSecondHalf(actionList, false);
		}, "actions"_a)
		.def_prop_ro("numGames", [](PyEnvSet& e) { return e.arenas.size(); })
		.def_prop_ro("numPlayers", [](PyEnvSet& e) { return e.state.numPlayers; })
		.def_prop_ro("obsSize", [](PyEnvSet& e) { return e.state.obs.size[1]; })
		.def_prop_ro("numActions", [](PyEnvSet& e) { return e.state.actionMasks.size[1]; })
		.def_prop_ro("obsQuerySize", [](PyEnvSet& e) { return e.obsBuilders[0]->GetQuerySize(); })
		.def_prop_ro("obsTokenSize", [](PyEnvSet& e) { return e.obsBuilders[0]->GetTokenSize(); })
		.def_prop_ro("obsVersion", [](PyEnvSet& e) { return e.obsVersion; })
		.def_prop_ro("actionTableHash", [](PyEnvSet& e) { return e.actionTableHash; })
		.def_prop_ro("obs", [](PyEnvSet& e) {
			auto& obs = e.state.obs;
			return View(obs.data, { obs.size[0], obs.size[1] });
		}, nb::rv_policy::reference_internal)
		.def_prop_ro("actionMasks", [](PyEnvSet& e) {
			auto& masks = e.state.actionMasks;
			return View(masks.data, { masks.size[0], masks.size[1] });
		}, nb::rv_policy::reference_internal)
		.def_prop_ro("rewards", [](PyEnvSet& e) {
			return View(e.state.rewards, { e.state.rewards.size() });
		}, nb::rv_policy::reference_internal)
		.def_prop_ro("terminals", [](PyEnvSet& e) {
			return View(e.state.terminals, { e.state.terminals.size() });
		}, nb::rv_policy::reference_internal)
		// Per-arena flag: false when that arena's obs builder produced a NaN/inf
		.def_prop_ro("obsFinite", [](PyEnvSet& e) {
			return View(e.state.obsFinite, { e.state.obsFinite.size() });
		}, nb::rv_policy::reference_internal)
		.def_prop_ro("arenaPlayerStartIdx", [](PyEnvSet& e) {
			return View(e.state.arenaPlayerStartIdx, { e.state.arenaPlayerStartIdx.size() });
		}, nb::rv_policy::reference_internal)
		.def("setAltObs", [](PyEnvSet& e, nb::object builder, const std::vector<int>& players, int period) {
			if (period <= 0)
				RG_ERR_CLOSE("setAltObs(): period must be positive");
			e.SetAltObs(nb::cast<ObsBuilder*>(builder), players, period);
			e.altObsBuilderRef = builder;
		}, "builder"_a, "players"_a, "period"_a)
		.def_prop_ro("altObs", [](PyEnvSet& e) {
			if (!e.altObsBuilder)
				RG_ERR_CLOSE("altObs: call setAltObs() first");
			return View(e.altObs.data, { e.altObs.size[0], e.altObs.size[1] });
		}, nb::rv_policy::reference_internal)
		// Per arena, 0 on the first obs after a reset
		.def_prop_ro("stepsSinceReset", [](PyEnvSet& e) {
			return View(e.stepsSinceReset, { e.stepsSinceReset.size() });
		}, nb::rv_policy::reference_internal)
		.def("copyStep", &CopyStep, "obsOut"_a, "masksOut"_a)
		.def("getStats", &GetStats)
		.def("getBallPos", &GetBallPos)
		.def("getLastRewards", &GetLastRewards)
		.def("getRewardViz", &GetRewardViz, "gameIdx"_a = 0)
		.def("getRenderState", &GetRenderState, "gameIdx"_a = 0)
		.def("getBallPred", &GetBallPred, "gameIdx"_a = 0)
		.def("setRewardWeight", [](PyEnvSet& e, int rewardIdx, float weight) {
			if (rewardIdx < 0 || rewardIdx >= (int)e.rewards[0].size())
				RG_ERR_CLOSE("setRewardWeight(): no reward " << rewardIdx << " (have " << e.rewards[0].size() << ")");
			e.SetRewardWeight(rewardIdx, weight);
		})
		.def_prop_ro("rewardNames", [](PyEnvSet& e) {
			std::vector<std::string> names;
			for (auto& weighted : e.rewards[0])
				names.push_back(weighted.reward->GetName());
			return names;
		});
}
