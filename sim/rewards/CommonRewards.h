#pragma once
#include "Reward.h"
#include "TimeToPos.h"
#include "../util/Math.h"
#include "../rocketsim/BallPredTracker.h"
#include <memory>

namespace RLGC {

	template<bool PlayerEventState::* VAR, bool NEGATIVE>
	class PlayerDataEventReward : public Reward {
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			bool val =  player.eventState.*VAR;

			if (NEGATIVE) {
				return -(float)val;
			} else {
				return (float)val;
			}
		}
	};

	typedef PlayerDataEventReward<&PlayerEventState::goal, false> PlayerGoalReward; // NOTE: Given only to the player who last touched the ball on the opposing team
	typedef PlayerDataEventReward<&PlayerEventState::assist, false> AssistReward;
	typedef PlayerDataEventReward<&PlayerEventState::shot, false> ShotReward;
	typedef PlayerDataEventReward<&PlayerEventState::shotPass, false> ShotPassReward;
	typedef PlayerDataEventReward<&PlayerEventState::save, false> SaveReward;
	typedef PlayerDataEventReward<&PlayerEventState::bump, false> BumpReward;
	typedef PlayerDataEventReward<&PlayerEventState::bumped, true> BumpedPenalty;
	typedef PlayerDataEventReward<&PlayerEventState::demo, false> DemoReward;
	typedef PlayerDataEventReward<&PlayerEventState::demoed, true> DemoedPenalty;

	// Rewards a goal by anyone on the team
	// NOTE: Already zero-sum
	class GoalReward : public Reward {
	public:
		float concedeScale;
		GoalReward(float concedeScale = -1) : concedeScale(concedeScale) {}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			if (!state.goalScored)
				return 0;

			bool scored = (player.team != RS_TEAM_FROM_Y(state.ball.pos.y));
			return scored ? 1 : concedeScale;
		}
	};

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

	class TouchBallReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			return player.ballTouchedStep;
		}
	};

	class SpeedReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			return player.vel.Length() / CommonValues::CAR_MAX_SPEED;
		}
	};

	class WavedashReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			if (!player.prev)
				return 0;

			if (player.isOnGround && (player.prev->isFlipping && !player.prev->isOnGround)) {
				return 1;
			} else {
				return 0;
			}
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

	// Mostly based on the classic Necto rewards
	// Total reward output for speeding the ball up to MAX_REWARDED_BALL_SPEED is 1.0
	// The bot can do this slowly (putting) or quickly (shooting)
	class TouchAccelReward : public Reward {
	public:
		constexpr static float MAX_REWARDED_BALL_SPEED = RLGC::Math::KPHToVel(110);

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (!state.prev)
				return 0;

			if (player.ballTouchedStep) {
				float prevSpeedFrac = RS_MIN(1, state.prev->ball.vel.Length() / MAX_REWARDED_BALL_SPEED);
				float curSpeedFrac = RS_MIN(1, state.ball.vel.Length() / MAX_REWARDED_BALL_SPEED);

				if (curSpeedFrac > prevSpeedFrac) {
					return (curSpeedFrac - prevSpeedFrac);
				} else {
					// Not speeding up the ball so we don't care
					return 0;
				}
			} else {
				return 0;
			}
		}
	};

	class StrongTouchReward : public Reward {
	public:
		float minRewardedVel, maxRewardedVel;
		StrongTouchReward(float minSpeedKPH = 20, float maxSpeedKPH = 130) {
			minRewardedVel = RLGC::Math::KPHToVel(minSpeedKPH);
			maxRewardedVel = RLGC::Math::KPHToVel(maxSpeedKPH);
		}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (!state.prev)
				return 0;

			if (player.ballTouchedStep) {
				float hitForce = (state.ball.vel - state.prev->ball.vel).Length();
				if (hitForce < minRewardedVel)
					return 0;

				return RS_MIN(1, hitForce / maxRewardedVel);
			} else {
				return 0;
			}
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

	// Moved to TimeToPos.h (validated against real RocketSim rollouts)

	class PossessionReward : public Reward {
	private:
		// 600 ticks = 5s, the furthest TimeToBall ever samples
		std::unique_ptr<BallPredTracker> bpt;
		float minBlue = 9999.f;
		float minOrange = 9999.f;
		float timeSinceTouch = 1.f;
		float kickoffScale = 10.f;
		int stepInterval = 1;
		int stepCount = 0;
		bool hasComputed = false;
		std::vector<float> orangeTimes, blueTimes; // Reused scratch buffers, cleared every PreStep

		// Sample horizons (ticks): fine early where possession gets decided, coarse far.
		// Each sample costs a full timeToPos3D, so fewer samples = most of the reward's cost.
		static constexpr int SAMPLE_TICKS[] = { 0, 30, 60, 90, 120, 180, 240, 330, 420, 510, 600 };
		static constexpr int NUM_SAMPLES = sizeof(SAMPLE_TICKS) / sizeof(SAMPLE_TICKS[0]);

		// Ball predictions cached for the current step: every player asks for the same
		// sample times, so the tracker is only read once per sample. Cleared in PreStep,
		// keeping the same lazy demand pattern (samples nobody asks for are never read)
		BallState predSamples[NUM_SAMPLES] = {};
		bool predSampled[NUM_SAMPLES] = {};

		const BallState& GetPredSample(int i) {
			if (!predSampled[i]) {
				constexpr float secondsPerTick = 1.0f / 120.0f; // same expression TimeToBall uses
				predSamples[i] = bpt->GetBallStateForTime(SAMPLE_TICKS[i] * secondsPerTick);
				predSampled[i] = true;
			}
			return predSamples[i];
		}

		// Earliest time (seconds) the player can touch the ball along its predicted path.
		// A touch at sample time T means the car gets within BALL_TOUCH_REACH of the
		// ball's position B(T) by time T (the ball is there then; arriving early is
		// fine, it waits). The scan finds the FIRST sample satisfying that - later
		// samples can only touch later - then refines the meeting between the previous
		// sample and this one. Samples the car can't reach in time contribute nothing:
		// by the time the car arrives, the ball has already moved on. Balls that outrun
		// the car return cap/unreachable.
		// cap: a time already known to be at or below this player's result. Returns the
		// true time whenever it beats the cap, and the cap otherwise, so a caller
		// computing a minimum gets the exact value while doing far less work
		float TimeToBall(const Player& player, float cap = 9999.f) {
			const float secondsPerTick = 1.0f / 120.0f;
			// Ball radius + car nose: contact happens at roughly this center distance
			constexpr float BALL_TOUCH_REACH = 150;

			EstimateCar car;
			car.pos = player.pos;
			car.vel = player.vel;
			car.forward = player.rotMat.forward;
			car.boost = player.boost;
			car.airborne = !player.isOnGround;
			car.canDoubleJump = player.HasFlipOrJump();

			float best = RS_MIN(9999.f, cap);
			float prevSampleTime = 0.f;
			for (int i = 0; i < NUM_SAMPLES; i++) {
				float sampleTime = SAMPLE_TICKS[i] * secondsPerTick;
				// Any later touch is after prevSampleTime: once the cap is at or below
				// that, nothing further can beat it
				if (i > 0 && best <= prevSampleTime)
					break;

				const BallState& ballPredState = GetPredSample(i);

				// A touch at sampleTime requires arriving at the ball's position by then.
				// The lower bound on the arrival already being past sampleTime means the
				// ball is gone before the car could possibly get there: skip
				if (i > 0) {
					Vec toBall = ballPredState.pos - car.pos;
					float gap = toBall.Length() - BALL_TOUCH_REACH;

					float bound = RS_MAX(gap, 0.f) / DriveEstimator::MAX_SPEED;
					bool groundRouteValid = !car.airborne && toBall.z <= BALL_TOUCH_REACH + 60;
					if (!groundRouteValid) {
						// Inverts timeToPos3D's optimistic aerial model (instant alignment,
						// boost straight along the line, no gravity) into an arrival-time
						// lower bound: the real aerial route can't beat it. Past the aerial
						// horizon the model can't cover the gap at all, matching the gate
						// inside timeToPos3D, which then returns unreachable
						float xy = toBall.Length2D(), z = toBall.z;
						float l3 = std::sqrt(xy * xy + z * z);
						float vxy = 0, vz = car.vel.z;
						if (xy > 1)
							vxy = Vec(toBall.x / xy, toBall.y / xy, 0).Dot(car.vel);
						float v0 = l3 > 1 ? RS_MAX((vxy * xy + vz * z) / l3, 0.f) : 0.f;
						float jumpAllowance = 2.f * DriveEstimator::JUMP_IMMEDIATE_VEL
							+ DriveEstimator::JUMP_SUSTAIN_ACCEL * DriveEstimator::JUMP_SUSTAIN_TICKS / 120.f;
						float tau = RS_MIN(car.boost / DriveEstimator::BOOST_USED_PER_SEC, DriveEstimator::AERIAL_MAX_TIME);
						float vEnd = RS_MIN(DriveEstimator::MAX_SPEED, v0 + jumpAllowance + DriveEstimator::BOOST_ACCEL * tau);

						float target = l3 - BALL_TOUCH_REACH;
						float coverTau = (v0 + vEnd) * 0.5f * tau; // Covered by the time boost runs out
						if (target <= 0)
							bound = 0.f;
						else if (target > coverTau + vEnd * (DriveEstimator::AERIAL_MAX_TIME - tau))
							bound = 9999.f;
						else if (target <= coverTau) {
							// Still in the boost ramp: cover(t) = (v0 + vStart + BA*t)/2 * t
							float b = v0 + jumpAllowance * 0.5f;
							bound = (-b + std::sqrt(b * b + DriveEstimator::BOOST_ACCEL * target))
								/ DriveEstimator::BOOST_ACCEL;
						} else {
							// Boost is out, constant vEnd for the rest of the horizon
							bound = tau + (target - coverTau) / vEnd;
						}
					}

					if (bound > sampleTime) {
						prevSampleTime = sampleTime;
						continue;
					}
				}

				// Capped at sampleTime: past it the car has failed to touch the ball here
				float reach = timeToPos3D(car, ballPredState.pos, BALL_TOUCH_REACH, sampleTime);
				if (reach <= sampleTime) {
					// The car beats the ball here: the true meeting is at or before
					// sampleTime. Refine between the previous sample and this one where
					// the chase catches up (r(T) = T)
					float lo = (reach <= prevSampleTime) ? 0.f : prevSampleTime;
					float hi = sampleTime;
					while (hi - lo > 2.f / 120.f) {
						float mid = 0.5f * (lo + hi);
						Vec midPos = bpt->GetBallStateForTime(mid).pos; // mid is in seconds
						float r = timeToPos3D(car, midPos, BALL_TOUCH_REACH, mid);
						if (r <= mid) hi = mid; else lo = mid;
					}
					best = RS_MIN(best, hi);
					break;
				}
				prevSampleTime = sampleTime;
			}

			return best;
		}

		public:
			// stepInterval > 1 skips the TimeToBall sweep on some steps and reuses the
			// previous values, making the possession signal slightly stale but halving
			// the cost at 2. 1 (default) computes it every step
			PossessionReward(float kickoff_scale = 0.f, int stepInterval = 1)
				: kickoffScale(kickoff_scale), stepInterval(RS_MAX(stepInterval, 1)) {};
			virtual void Reset(const GameState& state) override {
				// Compute fresh on the first step after any (re)spawn
				stepCount = 0;
				hasComputed = false;
				if (bpt) return;
				bpt = std::make_unique<BallPredTracker>(state.lastArena, 600);
			}

			// Reads only state computed by PreStep/GetReward, no extra work
			virtual void GetDebugInfo(std::vector<std::pair<std::string, float>>& out) override {
				out.push_back({ "MinTimeToBall Blue", minBlue });
				out.push_back({ "MinTimeToBall Orange", minOrange });
			}

		virtual void PreStep(const GameState& state) override {
			// Off-steps reuse the last computed team minimums (reward is a bit stale,
			// that's the trade-off for skipping the expensive sweep)
			if (stepInterval > 1 && hasComputed && (stepCount % stepInterval) != 0) {
				stepCount++;
				return;
			}
			stepCount++;
			hasComputed = true;

			// GetReward() returns 0 for a dead ball, so the sweep would be wasted work.
			// The debug minimums read as "unreachable" during kickoff freeze, which
			// matches: nobody can possess a ball that never moves
			if (state.ball.vel.IsZero()) {
				minBlue = minOrange = 9999.f;
				return;
			}

			bpt->UpdatePredFromArena(state.lastArena);

			memset(predSampled, 0, sizeof(predSampled));

			orangeTimes.clear();
			blueTimes.clear();

			// One team sweeps first, then the other sweeps capped at that team's minimum
			// (and each player at their own team's running minimum). A capped sweep
			// still finds any time that beats the cap exactly, so every time below
			// minOrange is exact and minBlue ends up exact whenever it wins. When blue
			// loses, its capped sweeps only return lower bounds >= minOrange, so
			// minBlue stays 9999 ("unreachable") instead of the true larger value:
			// both teams' rewards (minOrange < minBlue / minBlue < minOrange) come out
			// identical to an uncapped sweep either way
			minOrange = 9999.f;
			for (const Player& player : state.players)
				if (player.team == Team::ORANGE) {
					float time = TimeToBall(player, minOrange);
					orangeTimes.push_back(time);
					minOrange = RS_MIN(minOrange, time);
				}

			minBlue = 9999.f;
			for (const Player& player : state.players)
				if (player.team != Team::ORANGE) {
					float time = TimeToBall(player, RS_MIN(minOrange, minBlue));
					blueTimes.push_back(time);
					// Only exact arrivals can be below minOrange; capped-sweep lower
					// bounds are always >= the cap they failed to beat
					if (time < minOrange)
						minBlue = RS_MIN(minBlue, time);
				}
		}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (state.ball.vel.IsZero() || state.ball.pos.z == 0) {
				return 0;
			}

			float reward = 0;

			if (player.team == Team::ORANGE) {
				reward = minOrange < minBlue ? 1 : 0;
			}
			else {
				reward = minBlue < minOrange ? 1 : 0;
			}

			return reward;
		}
	};

	class AirTouchReward : public Reward {
	private:
		std::vector<float> cd;
	public:
		AirTouchReward()
			: cd({ 0, 0 }) {
		};

		virtual void PreStep(const GameState& state) {
			for (float i : cd) {
				i -= state.deltaTime;
			}
		}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			bool t = player.team == Team::BLUE;
			if (player.ballTouchedStep) {
				if (player.pos.z >= 150) {
					cd[t] = 1.f;
					const float MAX_TIME_IN_AIR = 1.75;
					float air_time_frac = RS_MIN(player.airTime, MAX_TIME_IN_AIR) / MAX_TIME_IN_AIR;
					float height_frac = (state.ball.pos.z / (CommonValues::CEILING_Z - CommonValues::BALL_RADIUS));
					float reward = RS_MIN(air_time_frac, height_frac);
					//std::cout << reward << "\n";
					//std::cout << height_frac << ", " << air_time_frac << "\n";
					if (player.hasDoubleJumped) {
						//std::cout << "double jump" << "\n";
						return reward * 2;
					}
					return reward;
				}
			}

			return 0;
		}
	};
}