#include "Common.h"
#include "../rewards/ZeroSumReward.h"
#include <algorithm>
#include <string>

// Flags are stored as bytes, numpy reads them as bools
static Array<bool> ToBoolArray(std::vector<uint8_t>&& vec, std::initializer_list<size_t> shape) {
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

static nb::list VecToList(const Vec& vec) {
	nb::list list;
	list.append(vec.x);
	list.append(vec.y);
	list.append(vec.z);
	return list;
}

static nb::dict PhysToDict(const PhysState& phys) {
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
