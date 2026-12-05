#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>

#include "EnvSet.h"
#include "GAE.h"
#include "Gather.h"
#include "obs/DefaultObs.h"
#include "obs/DefaultObsPadded.h"
#include "obs/AdvancedObs.h"
#include "obs/EnvixityObsPadded.h"
#include "obs/AttentionObs.h"
#include "obs/GalactusObs.h"
#include "rewards/CommonRewards.h"
#include "rewards/ZeroSumReward.h"
#include "actions/LookupTableAction.h"
#include "mutators/KickoffMutator.h"
#include "mutators/FuzzedKickoffMutator.h"
#include "mutators/RandomMutator.h"
#include "mutators/CombinedMutator.h"
#include "terminals/NoTouchCondition.h"
#include "terminals/TimeoutCondition.h"
#include "terminals/GoalScoreCondition.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace RLGC;

// Python owns the child reward, so don't let the wrapper delete it
struct PyZeroSumReward : ZeroSumReward {
	using ZeroSumReward::ZeroSumReward;
	~PyZeroSumReward() { child = NULL; }
};

// Holds on to the python env objects so the rewards etc. live as long as the env set
struct PyEnvSet : EnvSet {
	std::vector<nb::object> envs;
	nb::object altObsBuilderRef;
	using EnvSet::EnvSet;
};

template <typename T>
using Array = nb::ndarray<nb::numpy, T>;

template <typename T>
Array<T> View(std::vector<T>& vec, std::initializer_list<size_t> shape) {
	return Array<T>(vec.data(), shape.size(), shape.begin(), nb::handle());
}

// Moves the vector into a numpy array that owns it
template <typename T>
Array<T> ToArray(std::vector<T>&& vec, std::initializer_list<size_t> shape) {
	auto* owned = new std::vector<T>(std::move(vec));
	nb::capsule owner(owned, [](void* p) noexcept { delete (std::vector<T>*)p; });
	return Array<T>(owned->data(), shape.size(), shape.begin(), owner);
}

// Flags are stored as bytes, numpy reads them as bools
Array<bool> ToBoolArray(std::vector<uint8_t>&& vec, std::initializer_list<size_t> shape) {
	auto* owned = new std::vector<uint8_t>(std::move(vec));
	nb::capsule owner(owned, [](void* p) noexcept { delete (std::vector<uint8_t>*)p; });
	return Array<bool>((bool*)owned->data(), shape.size(), shape.begin(), owner);
}

// Every player (or every game) at once, "game" is each player's game index
nb::dict GetStats(PyEnvSet& e) {
	size_t numPlayers = e.state.numPlayers, numGames = e.arenas.size();
	std::vector<int> game(numPlayers);
	std::vector<float> pos(numPlayers * 3), vel(numPlayers * 3), boost(numPlayers);
	std::vector<uint8_t> team(numPlayers), onGround(numPlayers), touched(numPlayers), demoed(numPlayers);
	std::vector<uint8_t> goal(numPlayers), assist(numPlayers), shot(numPlayers), save(numPlayers), bump(numPlayers), demo(numPlayers);
	std::vector<uint8_t> goalScored(numGames), padActive(numGames * CommonValues::BOOST_LOCATIONS_AMOUNT);
	std::vector<float> ballPos(numGames * 3), ballVel(numGames * 3);

	for (size_t i = 0; i < numGames; i++) {
		auto& gs = e.state.gameStates[i];
		goalScored[i] = gs.goalScored;
		for (int k = 0; k < CommonValues::BOOST_LOCATIONS_AMOUNT; k++)
			padActive[i * CommonValues::BOOST_LOCATIONS_AMOUNT + k] = gs.boostPads[k];
		for (int k = 0; k < 3; k++) {
			ballPos[i * 3 + k] = gs.ball.pos[k];
			ballVel[i * 3 + k] = gs.ball.vel[k];
		}

		size_t start = e.state.arenaPlayerStartIdx[i];
		for (size_t j = 0; j < gs.players.size(); j++) {
			auto& player = gs.players[j];
			size_t p = start + j;
			game[p] = i;
			for (int k = 0; k < 3; k++) {
				pos[p * 3 + k] = player.pos[k];
				vel[p * 3 + k] = player.vel[k];
			}
			team[p] = (uint8_t)player.team;
			boost[p] = player.boost;
			onGround[p] = player.isOnGround;
			touched[p] = player.ballTouchedStep;
			demoed[p] = player.isDemoed;

			auto& events = player.eventState;
			goal[p] = events.goal;
			assist[p] = events.assist;
			shot[p] = events.shot;
			save[p] = events.save;
			bump[p] = events.bump;
			demo[p] = events.demo;
		}
	}

	nb::dict d;
	d["game"] = ToArray(std::move(game), { numPlayers });
	d["pos"] = ToArray(std::move(pos), { numPlayers, 3 });
	d["vel"] = ToArray(std::move(vel), { numPlayers, 3 });
	d["team"] = ToArray(std::move(team), { numPlayers });
	d["boost"] = ToArray(std::move(boost), { numPlayers });
	d["onGround"] = ToBoolArray(std::move(onGround), { numPlayers });
	d["touched"] = ToBoolArray(std::move(touched), { numPlayers });
	d["demoed"] = ToBoolArray(std::move(demoed), { numPlayers });
	d["goal"] = ToBoolArray(std::move(goal), { numPlayers });
	d["assist"] = ToBoolArray(std::move(assist), { numPlayers });
	d["shot"] = ToBoolArray(std::move(shot), { numPlayers });
	d["save"] = ToBoolArray(std::move(save), { numPlayers });
	d["bump"] = ToBoolArray(std::move(bump), { numPlayers });
	d["demo"] = ToBoolArray(std::move(demo), { numPlayers });
	d["ballPos"] = ToArray(std::move(ballPos), { numGames, 3 });
	d["ballVel"] = ToArray(std::move(ballVel), { numGames, 3 });
	d["goalScored"] = ToBoolArray(std::move(goalScored), { numGames });
	d["padActive"] = ToBoolArray(std::move(padActive), { numGames, (size_t)CommonValues::BOOST_LOCATIONS_AMOUNT });
	return d;
}

// Just getStats()["ballPos"] (numGames, 3), for the per-step outcome checks that
// only need which goal the ball ended in
Array<float> GetBallPos(PyEnvSet& e) {
	size_t numGames = e.arenas.size();
	std::vector<float> ballPos(numGames * 3);
	for (size_t i = 0; i < numGames; i++)
		for (int k = 0; k < 3; k++)
			ballPos[i * 3 + k] = e.state.gameStates[i].ball.pos[k];
	return ToArray(std::move(ballPos), { numGames, 3 });
}

nb::list VecToList(const Vec& vec) {
	nb::list list;
	list.append(vec.x);
	list.append(vec.y);
	list.append(vec.z);
	return list;
}

nb::dict PhysToDict(const PhysState& phys) {
	nb::dict d;
	d["pos"] = VecToList(phys.pos);
	d["forward"] = VecToList(phys.rotMat.forward);
	d["right"] = VecToList(phys.rotMat.right);
	d["up"] = VecToList(phys.rotMat.up);
	d["vel"] = VecToList(phys.vel);
	d["ang_vel"] = VecToList(phys.angVel);
	return d;
}

// One game in RocketSimVis's format (see its networking-format.md)
nb::dict GetRenderState(PyEnvSet& e, int gameIdx) {
	if (gameIdx < 0 || gameIdx >= e.arenas.size())
		RG_ERR_CLOSE("getRenderState(): no game " << gameIdx);
	auto& gs = e.state.gameStates[gameIdx];

	nb::list cars;
	for (auto& player : gs.players) {
		nb::dict car;
		car["car_id"] = player.carId;
		car["team_num"] = (int)player.team;
		car["phys"] = PhysToDict(player);
		car["boost_amount"] = player.boost;
		car["on_ground"] = player.isOnGround;
		car["has_flip"] = player.HasFlipOrJump();
		car["is_demoed"] = player.isDemoed;
		// Not used by RocketSimVis, the RLBot bot's tests compare against them
		car["has_jumped"] = player.hasJumped;
		car["has_double_jumped"] = player.hasDoubleJumped;
		car["has_flipped"] = player.hasFlipped;
		car["air_time_since_jump"] = player.airTimeSinceJump;
		car["world_contact_z"] = player.worldContact.hasContact ? player.worldContact.contactNormal.z : 0;

		nb::dict controls;
		controls["throttle"] = player.prevAction.throttle;
		controls["steer"] = player.prevAction.steer;
		controls["pitch"] = player.prevAction.pitch;
		controls["yaw"] = player.prevAction.yaw;
		controls["roll"] = player.prevAction.roll;
		controls["boost"] = player.prevAction.boost;
		controls["jump"] = player.prevAction.jump;
		controls["handbrake"] = player.prevAction.handbrake;
		car["controls"] = controls;
		cars.append(car);
	}

	nb::list pads, padTimers;
	for (bool active : gs.boostPads)
		pads.append(active);
	for (float timer : gs.boostPadTimers)
		padTimers.append(timer);

	nb::dict d;
	d["gamemode"] = gs.lastArena ? GAMEMODE_STRS[(int)gs.lastArena->gameMode] : "soccar";
	d["ball_phys"] = PhysToDict(gs.ball);
	d["cars"] = cars;
	d["boost_pad_states"] = pads;
	d["boost_pad_timers"] = padTimers;
	return d;
}

// Last unweighted reward of each reward function, from one random player per game
Array<float> GetLastRewards(PyEnvSet& e) {
	size_t numRewards = e.rewards[0].size();
	std::vector<float> result(e.arenas.size() * numRewards, 0);
	for (size_t i = 0; i < e.arenas.size(); i++) {
		auto& last = e.state.lastRewards[i];
		if (last.size() != numRewards && !last.empty())
			RG_ERR_CLOSE("lastRewards: every game needs the same rewards");
		std::copy(last.begin(), last.end(), result.begin() + i * numRewards);
	}
	return ToArray(std::move(result), { e.arenas.size(), numRewards });
}

// Per-reward per-player raw values captured during the last StepSecondHalf,
// for the reward visualizer. Requires the EnvSet to be made with vizRewards=true.
// "values" are the reward's own output before zero-sum mixing, "valuesMixed" are
// what actually got aggregated (they only differ for zero-sum wrapped rewards).
nb::dict GetRewardViz(PyEnvSet& e, int gameIdx) {
	if (gameIdx < 0 || gameIdx >= e.arenas.size())
		RG_ERR_CLOSE("getRewardViz(): no game " << gameIdx);
	if (!e.config.vizRewards)
		RG_ERR_CLOSE("getRewardViz(): reward viz is disabled, make the EnvSet with vizRewards=true");

	auto& weightedRewards = e.rewards[gameIdx];
	auto& values = e.vizRawValues[gameIdx];
	auto& valuesMixed = e.vizRewardValues[gameIdx];
	size_t numPlayers = e.arenas[gameIdx]->_cars.size();

	nb::list names, weights, zeroSum, debug;
	for (auto& weighted : weightedRewards) {
		names.append(weighted.reward->GetName());
		weights.append(weighted.weight);
		zeroSum.append(dynamic_cast<const ZeroSumReward*>(weighted.reward) != NULL);

		nb::list pairs;
		std::vector<std::pair<std::string, float>> info;
		weighted.reward->GetDebugInfo(info);
		for (auto& pair : info) {
			nb::list pyPair;
			pyPair.append(pair.first);
			pyPair.append(pair.second);
			pairs.append(pyPair);
		}
		debug.append(pairs);
	}

	std::vector<float> valuesCopy = values;
	std::vector<float> valuesMixedCopy = valuesMixed;
	nb::dict d;
	d["names"] = names;
	d["weights"] = weights;
	d["zeroSum"] = zeroSum;
	d["values"] = ToArray(std::move(valuesCopy), { weightedRewards.size(), numPlayers });
	d["valuesMixed"] = ToArray(std::move(valuesMixedCopy), { weightedRewards.size(), numPlayers });
	d["debug"] = debug;
	return d;
}

// Predicted ball path of one game, index 0 is the current ball state
nb::dict GetBallPred(PyEnvSet& e, int gameIdx) {
	if (gameIdx < 0 || gameIdx >= e.arenas.size())
		RG_ERR_CLOSE("getBallPred(): no game " << gameIdx);
	auto* tracker = e.ballPredTrackers[gameIdx];
	if (!tracker)
		RG_ERR_CLOSE("getBallPred(): ball prediction is disabled, make the EnvSet with ballPredTicks > 0");

	// Prediction is lazy, refresh from the live ball now (reuse path makes this cheap if fresh)
	tracker->UpdatePredFromArena(e.arenas[gameIdx]);
	// The horizon rolls on demand, extend it to the full length for the returned arrays
	tracker->GetBallStateForTime((tracker->numPredTicks - 1) * tracker->ballPredArena->tickTime);

	size_t numTicks = tracker->LogicalSize();
	std::vector<float> pos(numTicks * 3), vel(numTicks * 3);
	for (size_t i = 0; i < numTicks; i++) {
		auto& predState = tracker->predData[tracker->headOffset + i];
		for (int k = 0; k < 3; k++) {
			pos[i * 3 + k] = predState.pos[k];
			vel[i * 3 + k] = predState.vel[k];
		}
	}

	nb::dict d;
	d["pos"] = ToArray(std::move(pos), { numTicks, 3 });
	d["vel"] = ToArray(std::move(vel), { numTicks, 3 });
	d["tickTime"] = tracker->ballPredArena->tickTime;
	d["numFullRepreds"] = tracker->numFullRepreds;
	d["numReuseUpdates"] = tracker->numReuseUpdates;
	return d;
}

template <typename T>
T* GetObj(nb::handle env, const char* name) {
	nb::object obj = env.attr(name);
	if (obj.is_none())
		RG_ERR_CLOSE("Env." << name << " was not set");
	return nb::cast<T*>(obj);
}

PyEnvSet* MakeEnvSet(nb::list envList, int tickSkip, int actionDelay, bool saveRewards, int ballPredTicks, bool vizRewards, int numThreads) {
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

// Python side of Gather (see Gather.h). Every index is checked, a bad one would write
// out of bounds. out is 2D: same dtype as the steps copies, fp16 from fp32 converts
static void GatherRows(
	nb::list steps,
	nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> order,
	nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> bounds,
	nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> playerIdx,
	nb::ndarray<nb::ndim<2>, nb::c_contig, nb::device::cpu> out,
	int numThreads) {

	size_t numSteps = nb::len(steps), numRows = out.shape(0), width = out.shape(1);
	if (bounds.shape(0) != numSteps + 1 || order.shape(0) != numRows || playerIdx.shape(0) != numRows)
		RG_ERR_CLOSE("gatherRows(): bounds needs numSteps + 1 entries, order and playerIdx one per output row");
	if (!numSteps || !numRows)
		return;

	// The arrays keep the step buffers alive while the GIL is released
	using StepArray = nb::ndarray<nb::ro, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
	std::vector<StepArray> arrays;
	std::vector<const void*> ptrs;
	arrays.reserve(numSteps);
	for (nb::handle step : steps) {
		StepArray a = nb::cast<StepArray>(step, false);
		if (!arrays.empty() && (a.shape(0) != arrays[0].shape(0) || a.dtype() != arrays[0].dtype()))
			RG_ERR_CLOSE("gatherRows(): every step needs the same shape and dtype");
		if (a.shape(1) != width)
			RG_ERR_CLOSE("gatherRows(): step width " << a.shape(1) << " doesn't match the output's " << width);
		ptrs.push_back(a.data());
		arrays.push_back(std::move(a));
	}

	const int64_t* pOrder = order.data();
	const int64_t* pBounds = bounds.data();
	const int64_t* pPlayers = playerIdx.data();
	for (size_t t = 0; t < numSteps; t++)
		if (pBounds[t] < 0 || pBounds[t] > pBounds[t + 1] || pBounds[t + 1] > (int64_t)numRows)
			RG_ERR_CLOSE("gatherRows(): bad bounds at step " << t);
	for (size_t i = 0; i < numRows; i++) {
		if (pOrder[i] < 0 || pOrder[i] >= (int64_t)numRows)
			RG_ERR_CLOSE("gatherRows(): order out of range");
		if (pPlayers[i] < 0 || pPlayers[i] >= (int64_t)arrays[0].shape(0))
			RG_ERR_CLOSE("gatherRows(): playerIdx out of range");
	}

	nb::dlpack::dtype src = arrays[0].dtype(), dst = out.dtype();
	bool toHalf = src == nb::dtype<float>() && dst.code == (uint8_t)nb::dlpack::dtype_code::Float && dst.bits == 16;
	if (!toHalf && src != dst)
		RG_ERR_CLOSE("gatherRows(): the output dtype must match the steps, or be fp16 for fp32 steps");

	void* pOut = out.data();
	numThreads = numThreads < 1 ? 1 : numThreads;
	nb::gil_scoped_release release;
	if (toHalf) {
		RLGC::Gather::RowsToHalf((const float* const*)ptrs.data(), numSteps, pOrder, pBounds,
			pPlayers, width, (uint16_t*)pOut, numThreads);
	} else {
		RLGC::Gather::Rows(ptrs.data(), numSteps, pOrder, pBounds,
			pPlayers, width * (dst.bits / 8), pOut, numThreads);
	}
}

NB_MODULE(_sim, m) {
	m.def("gatherRows", &GatherRows, "steps"_a, "order"_a, "bounds"_a, "playerIdx"_a, "out"_a, "numThreads"_a = 4);

	m.def("init", [](std::string meshesPath, bool silent) { RocketSim::Init(meshesPath, silent); }, "meshesPath"_a = "collision_meshes", "silent"_a = false);
	// Broadphase memory/perf mode for arenas created after this call: "balanced" (default), "light", "heavy"
	m.def("setMemWeightMode", [](const std::string& mode) {
		static const char* MODES[] = { "balanced", "light", "heavy" };
		for (uint8_t i = 0; i < 3; i++)
			if (mode == MODES[i]) {
				RocketSim::SetMemWeightMode(i);
				return;
			}
		RG_ERR_CLOSE("setMemWeightMode(): unknown mode '" << mode << "' (balanced, light, heavy)");
	}, "mode"_a);
	// Shares per-step solver/contact scratch per worker thread instead of growing it per arena
	m.def("setStepBuffersEnabled", [](bool enabled) { RocketSim::SetStepBuffersEnabled(enabled); }, "enabled"_a);

	// Seeds RocketSim's global RNG (kickoff spawns, RandomMutator), for reproducible tests
	m.def("seedRng", [](int seed) { RocketSim::Math::GetRandEngine().seed(seed); }, "seed"_a);

	nb::enum_<GameMode>(m, "GameMode")
		.value("soccar", GameMode::SOCCAR)
		.value("hoops", GameMode::HOOPS)
		.value("heatseeker", GameMode::HEATSEEKER)
		.value("snowday", GameMode::SNOWDAY);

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

	m.def("gae", [](
		nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu> rews,
		nb::ndarray<int8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> terminals,
		nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu> values,
		nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu> truncValues,
		float gamma, float lambda, float returnStd, float clipRange) {

		size_t n = rews.shape(0);
		if (terminals.shape(0) != n || values.shape(0) != n || truncValues.shape(0) != n)
			RG_ERR_CLOSE("gae(): all inputs need the same length");

		std::vector<float> advantages(n), returns(n);
		float clipPortion = GAE::Compute(
			n, rews.data(), terminals.data(), values.data(), truncValues.data(),
			advantages.data(), returns.data(),
			gamma, lambda, returnStd, clipRange
		);
		return nb::make_tuple(ToArray(std::move(advantages), { n }), ToArray(std::move(returns), { n }), clipPortion);
	}, "rews"_a, "terminals"_a, "values"_a, "truncValues"_a, "gamma"_a, "lam"_a, "returnStd"_a, "clipRange"_a);

	// Obs builders
	nb::class_<ObsBuilder>(m, "ObsBuilder");
	nb::class_<DefaultObs, ObsBuilder>(m, "DefaultObs").def(nb::init<>());
	nb::class_<DefaultObsPadded, DefaultObs>(m, "DefaultObsPadded").def(nb::init<int>(), "maxPlayers"_a);
	nb::class_<AdvancedObs, ObsBuilder>(m, "AdvancedObs").def(nb::init<>());
	nb::class_<EnvixityObsPadded, AdvancedObs>(m, "EnvixityOBSPadded").def(nb::init<int, bool, bool, bool>(),
		"maxPlayers"_a, "shuffleSlots"_a = true, "ballPred"_a = false, "attention"_a = false);
	nb::class_<AttentionObs, AdvancedObs>(m, "AttentionObs").def(nb::init<int>(), "maxPlayers"_a = 3);
	nb::class_<GalactusObs, AdvancedObs>(m, "GalactusObs")
		.def(nb::init<int, bool>(), "maxPlayers"_a = 3, "shuffleSlots"_a = true);

	// Action parsers
	nb::class_<ActionParser>(m, "ActionParser");
	nb::class_<LookupTableAction, ActionParser>(m, "LookupTableAction").def(nb::init<>());

	// State setters
	nb::class_<StateMutator>(m, "StateMutator");
	nb::class_<KickoffMutator, StateMutator>(m, "KickoffMutator").def(nb::init<>());
	nb::class_<FuzzedKickoffMutator, StateMutator>(m, "FuzzedKickoffMutator").def(nb::init<>());
	nb::class_<RandomMutator, StateMutator>(m, "RandomMutator")
		.def(nb::init<bool, bool, bool>(), "randBallSpeed"_a, "randCarSpeed"_a, "carsOnGround"_a);
	nb::class_<CombinedMutator, StateMutator>(m, "CombinedMutator")
		.def(nb::init<const std::vector<std::pair<StateMutator*, float>>&>(), "mutators"_a, nb::keep_alive<1, 2>());

	// Terminal conditions
	nb::class_<TerminalCondition>(m, "TerminalCondition");
	nb::class_<NoTouchCondition, TerminalCondition>(m, "NoTouchCondition").def(nb::init<float>(), "maxTime"_a);
	nb::class_<TimeoutCondition, TerminalCondition>(m, "TimeoutCondition").def(nb::init<float>(), "maxTime"_a);
	nb::class_<GoalScoreCondition, TerminalCondition>(m, "GoalScoreCondition").def(nb::init<>());

	// Rewards
	nb::class_<Reward>(m, "Reward");
#define REWARD(name) nb::class_<name, Reward>(m, #name).def(nb::init<>())
	REWARD(PlayerGoalReward);
	REWARD(AssistReward);
	REWARD(ShotReward);
	REWARD(ShotPassReward);
	REWARD(SaveReward);
	REWARD(BumpReward);
	REWARD(BumpedPenalty);
	REWARD(DemoReward);
	REWARD(DemoedPenalty);
	REWARD(VelocityPlayerToBallReward);
	REWARD(FaceBallReward);
	REWARD(EnergyReward);
	REWARD(AirTouchReward);
	REWARD(KickoffProximityReward);
	REWARD(TouchBallReward);
	REWARD(SpeedReward);
	REWARD(WavedashReward);
	REWARD(WalldashReward);
	REWARD(PickupBoostReward);
	REWARD(AirReward);
	REWARD(TouchAccelReward);
#undef REWARD
	nb::class_<GoalReward, Reward>(m, "GoalReward").def(nb::init<float>(), "concedeScale"_a = -1);
	nb::class_<VelocityReward, Reward>(m, "VelocityReward").def(nb::init<bool>(), "isNegative"_a = false);
	nb::class_<VelocityBallToGoalReward, Reward>(m, "VelocityBallToGoalReward").def(nb::init<bool>(), "ownGoal"_a = false);
	nb::class_<SaveBoostReward, Reward>(m, "SaveBoostReward").def(nb::init<float>(), "exponent"_a = 0.5f);
	nb::class_<StrongTouchReward, Reward>(m, "StrongTouchReward")
		.def(nb::init<float, float>(), "minSpeedKPH"_a = 20, "maxSpeedKPH"_a = 130);
	nb::class_<ChainDashReward, Reward>(m, "ChainDashReward")
		.def(nb::init<float, int, float, float>(), "window"_a = 1.4f, "maxChain"_a = 3, "maxSpeedLoss"_a = 2300.f,
			"minGain"_a = 0.f);
	nb::class_<AerialDistanceReward, Reward>(m, "AerialDistanceReward")
		.def(nb::init<float, float, float, float>(),
			"heightScale"_a, "distanceScale"_a, "minTouchGap"_a = 0.3f, "minSeparation"_a = 250.f);
	nb::class_<PossessionReward, Reward>(m, "PossessionReward")
		.def(nb::init<int>(), "stepInterval"_a = 1);
	nb::class_<PyZeroSumReward, Reward>(m, "ZeroSumReward")
		.def(nb::init<Reward*, float, float>(), "child"_a, "teamSpirit"_a, "opponentScale"_a = 1, nb::keep_alive<1, 2>());
}
