#pragma once
#include "Reward.h"
#include <cfloat>
#include <cmath>

// Movement, boost, ball direction and kickoff rewards
namespace RLGC {

	// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/reward_functions/common_rewards/misc_rewards.py
	class VelocityReward : public Reward {
	public:
		bool isNegative;
		VelocityReward(bool isNegative = false) : isNegative(isNegative) {}
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			return player.vel.Length() / CommonValues::CAR_MAX_SPEED * (1 - 2 * isNegative);
		}
	};

	// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/reward_functions/common_rewards/ball_goal_rewards.py
	class VelocityBallToGoalReward : public Reward {
	public:
		bool ownGoal = false;
		VelocityBallToGoalReward(bool ownGoal = false) : ownGoal(ownGoal) {}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			bool targetOrangeGoal = player.team == Team::BLUE;
			if (ownGoal)
				targetOrangeGoal = !targetOrangeGoal;

			Vec targetPos = targetOrangeGoal ? CommonValues::ORANGE_GOAL_BACK : CommonValues::BLUE_GOAL_BACK;
			
			Vec ballDirToGoal = (targetPos - state.ball.pos).Normalized();
			return ballDirToGoal.Dot(state.ball.vel / CommonValues::BALL_MAX_SPEED);
		}
	};

	// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/reward_functions/common_rewards/player_ball_rewards.py
	class VelocityPlayerToBallReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			Vec dirToBall = (state.ball.pos - player.pos).Normalized();
			Vec normVel = player.vel / CommonValues::CAR_MAX_SPEED;
			return dirToBall.Dot(normVel);
		}
	};

	// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/reward_functions/common_rewards/player_ball_rewards.py
	class FaceBallReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			Vec dirToBall = (state.ball.pos - player.pos).Normalized();
			return player.rotMat.forward.Dot(dirToBall);
		}
	};

	class SpeedReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			return player.vel.Length() / CommonValues::CAR_MAX_SPEED;
		}
	};

	class PickupBoostReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (!player.prev)
				return 0;

			if (player.boost > player.prev->boost) {
				return sqrtf(player.boost / 100.f) - sqrtf(player.prev->boost / 100.f);
			} else {
				return 0;
			}
		}
	};

	// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/reward_functions/common_rewards/misc_rewards.py
	class SaveBoostReward : public Reward {
	public:
		float exponent;
		SaveBoostReward(float exponent = 0.5f) : exponent(exponent) {}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			return RS_CLAMP(powf(player.boost / 100, exponent), 0, 1);
		}
	};


	class AirReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			return !player.isOnGround;
		}
	};

	class EnergyReward : public Reward {
	public:

		// Rocket League car mass in uu/kg, no constant for this exists in CommonValues
		constexpr static float CAR_MASS = 180;
		constexpr static float PER_BOOST_POTENTIAL = (0.5f * CAR_MASS * (3000 * 3000)) / 100;
		constexpr static float JUMP_VEL = 292;
		constexpr static float JUMP_POTENTIAL = 0.5f * CAR_MASS * ((JUMP_VEL * 2) * (JUMP_VEL * 2));
		constexpr static float MAX_ENERGY =
			100 * PER_BOOST_POTENTIAL
			+ JUMP_POTENTIAL
			+ (CAR_MASS * -CommonValues::GRAVITY_Z * (CommonValues::CEILING_Z - 17))
			+ (0.5f * CAR_MASS * (CommonValues::CAR_MAX_SPEED * CommonValues::CAR_MAX_SPEED));

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			float velocity = player.vel.Length();
			float energy = 0;

			// Potential energy (the 1.1 accounts for the car's center of mass sitting above its position origin)
			energy += 1.1f * CAR_MASS * -CommonValues::GRAVITY_Z * player.pos.z;

			// Kinetic energy
			energy += 0.5f * CAR_MASS * velocity * velocity;

			// Energy from having boost
			energy += PER_BOOST_POTENTIAL * player.boost;

			// Energy from having a jump available
			if (!player.hasJumped)
				energy += JUMP_POTENTIAL;

			// Energy from having a flip available (cheat a bit to encourage dodge usage)
			bool hasFlip = player.isOnGround || (player.hasJumped && !player.hasFlipped);
			if (hasFlip) {
				float dodgeImpulse = (velocity <= 1700) ? (500 + velocity / 17) : (600 - (velocity - 1700));
				dodgeImpulse = RS_MAX(dodgeImpulse - 25, 0);
				energy += 0.9f * 0.5f * CAR_MASS * dodgeImpulse * dodgeImpulse;
			}

			float normEnergy = energy / MAX_ENERGY;
			if (player.isDemoed)
				normEnergy = 0;

			return normEnergy;
		}
	};

	class KickoffProximityReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			if (state.ball.vel.IsZero()) {
				// Min distances in one pass, same values the per-team distance lists produced
				float allyDist = FLT_MAX;
				float opponentDist = FLT_MAX;
				for (auto& _player : state.players) {
					float dist = _player.pos.Dist(state.ball.pos);
					if (_player.team == player.team)
						allyDist = RS_MIN(allyDist, dist);
					else
						opponentDist = RS_MIN(opponentDist, dist);
				}

				if (allyDist < opponentDist && allyDist > 1450) {
					return 1;
				}
				else if (allyDist < 1450) {
					return 0;
				}
				else {
					return -1;
				}
			}
			return 0;
		}
	};
}
