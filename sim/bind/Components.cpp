// The pluggable env components. New ones get registered here
#include "Common.h"
#include "../obs/DefaultObs.h"
#include "../obs/DefaultObsPadded.h"
#include "../obs/AdvancedObs.h"
#include "../obs/EnvixityObsPadded.h"
#include "../obs/AttentionObs.h"
#include "../obs/GalactusObs.h"
#include "../rewards/CommonRewards.h"
#include "../rewards/ZeroSumReward.h"
#include "../actions/LookupTableAction.h"
#include "../mutators/KickoffMutator.h"
#include "../mutators/FuzzedKickoffMutator.h"
#include "../mutators/RandomMutator.h"
#include "../mutators/CombinedMutator.h"
#include "../terminals/NoTouchCondition.h"
#include "../terminals/TimeoutCondition.h"
#include "../terminals/GoalScoreCondition.h"

// Python owns the child reward, so don't let the wrapper delete it
struct PyZeroSumReward : ZeroSumReward {
	using ZeroSumReward::ZeroSumReward;
	~PyZeroSumReward() { child = NULL; }
};

void BindComponents(nb::module_& m) {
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
