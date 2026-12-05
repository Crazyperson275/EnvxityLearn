#pragma once
#include "Reward.h"
#include "TimeToPos.h"
#include "../util/Math.h"
#include "../rocketsim/BallPredTracker.h"
#include <cmath>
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

	// Finds dodge landings (dashes) and measures the time and speed gain of each one.
	// The dodge impulse lands the moment the flip starts, so the gain is taken from the
	// velocity BEFORE the flip to the velocity at landing, both projected onto the landing
	// surface (the car's up vector), which works on the floor and on walls alike
	class DashTracker {
	public:
		// Longest flip-start-to-landing time that still counts as a dash, a normal flip takes longer
		float maxTime;
		DashTracker(float maxTime = 0.3f) : maxTime(maxTime) {}

		struct Dash {
			bool landed = false;
			float gain = 0;  // Surface speed gained over the whole dodge (uu/s), can be negative
			float speed = 0; // Surface speed at landing
			float time = 0;  // Steps from the one the flip started in to the landing one, in seconds
		};

	private:
		struct Flip {
			bool active = false;
			Vec startVel = {};
			float time = 0; // Time since the step the flip started in
		};

		std::vector<Flip> flips;
		std::vector<Dash> dashes;

		static float SurfaceSpeed(const Vec& vel, const Vec& up) {
			return (vel - up * vel.Dot(up)).Length();
		}

	public:
		void Reset(size_t numPlayers) {
			flips.assign(numPlayers, Flip());
			dashes.assign(numPlayers, Dash());
		}

		void Update(const GameState& state) {
			size_t n = state.players.size();
			if (flips.size() != n)
				Reset(n);

			for (size_t i = 0; i < n; i++) {
				const Player& p = state.players[i];
				Flip& flip = flips[i];
				dashes[i] = Dash();

				if (!p.prev || p.isDemoed || p.prev->isDemoed) {
					flip = Flip();
					continue;
				}

				if (flip.active)
					flip.time += state.deltaTime;

				// No check that the car was airborne at the previous step: a quick walldash
				// jumps and dodges so fast that it still read as on the surface there
				if (!p.prev->hasFlipped && p.hasFlipped) {
					// Flip started during this step
					flip = { true, p.prev->vel, 0 };
				}

				// A flip that starts and lands inside one step is already cleared from
				// hasFlipped, but it leaves isFlipping set or flipTime restarted
				bool sameStep = !flip.active && !p.prev->hasFlipped && p.prev->HasFlipOrJump()
					&& ((p.isFlipping && !p.prev->isFlipping) || p.flipTime < p.prev->flipTime);

				if (!p.isOnGround)
					continue;

				if (sameStep || (flip.active && flip.time <= maxTime + state.deltaTime * 0.5f)) {
					Vec startVel = sameStep ? p.prev->vel : flip.startVel;
					Vec up = p.rotMat.up;
					float speed = SurfaceSpeed(p.vel, up);
					dashes[i] = { true, speed - SurfaceSpeed(startVel, up), speed, flip.time };
				}

				flip = Flip(); // On the ground, so any flip is over
			}
		}

		Dash Get(int playerIndex) const {
			if (playerIndex < 0 || playerIndex >= (int)dashes.size())
				return Dash();
			return dashes[playerIndex];
		}
	};

	// Pays once per dash, for the speed gained (full reward at +500 uu/s)
	class WavedashReward : public Reward {
	private:
		DashTracker tracker;
	public:
		virtual void Reset(const GameState& state) override { tracker.Reset(state.players.size()); }
		virtual void PreStep(const GameState& state) override { tracker.Update(state); }

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			DashTracker::Dash dash = tracker.Get(player.index);
			if (!dash.landed || player.pos.z >= 100)
				return 0;
			return RS_CLAMP(dash.gain / 500.f, 0, 1);
		}
	};

	// Dashes landing above the floor. Unlike WavedashReward this doesn't ask for a speed
	// gain: gravity and the push into the wall eat it on a good walldash. Pays for getting
	// back onto the surface quickly (1 for landing at once, falling to 0 at maxTime),
	// scaled by speed along the surface at landing / CAR_MAX_SPEED, never less than minSpeedFactor
	class WalldashReward : public Reward {
	public:
		float maxTime, minSpeedFactor;
	private:
		DashTracker tracker;
	public:
		// 0.65s is how long a flip's torque lasts
		WalldashReward(float maxTime = 0.65f, float minSpeedFactor = 0.025f)
			: maxTime(maxTime), minSpeedFactor(minSpeedFactor), tracker(maxTime) {}

		virtual void Reset(const GameState& state) override { tracker.Reset(state.players.size()); }
		virtual void PreStep(const GameState& state) override { tracker.Update(state); }

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			DashTracker::Dash dash = tracker.Get(player.index);
			if (!dash.landed || player.pos.z < 100)
				return 0;

			float quickness = RS_CLAMP(1 - dash.time / (maxTime + state.deltaTime), 0, 1);
			return quickness * RS_CLAMP(dash.speed / CommonValues::CAR_MAX_SPEED, minSpeedFactor, 1);
		}
	};

	// Rewards ground dashes chained back to back (same dash detection as WavedashReward).
	// Only dashes gaining at least `minGain` count. The first dash of a chain pays nothing;
	// each follow-up that lands within `window` seconds pays min(chain - 1, maxChain) / maxChain,
	// scaled by speed / CAR_MAX_SPEED. A dash losing more than `maxSpeedLoss` breaks the chain.
	class ChainDashReward : public Reward {
	public:
		float window;
		int maxChain;
		float maxSpeedLoss;
		float minGain;

	private:
		struct Chain {
			int count = 0;
			float timeSinceDash = 0;
		};

		DashTracker tracker;
		std::vector<Chain> chains;
		std::vector<float> rewards;

	public:
		ChainDashReward(float window = 1.4f, int maxChain = 3, float maxSpeedLoss = 2300.f, float minGain = 0.f)
			: window(window), maxChain(RS_MAX(maxChain, 1)), maxSpeedLoss(maxSpeedLoss), minGain(minGain) {}

		virtual void Reset(const GameState& state) override {
			tracker.Reset(state.players.size());
			chains.assign(state.players.size(), Chain());
			rewards.assign(state.players.size(), 0);
		}

		virtual void PreStep(const GameState& state) override {
			size_t n = state.players.size();
			if (chains.size() != n)
				chains.assign(n, Chain());
			rewards.assign(n, 0);
			tracker.Update(state);

			for (size_t i = 0; i < n; i++) {
				const Player& p = state.players[i];
				Chain& c = chains[i];

				if (p.isDemoed) {
					c = Chain();
					continue;
				}

				c.timeSinceDash += state.deltaTime;

				DashTracker::Dash dash = tracker.Get((int)i);
				if (!dash.landed || p.pos.z >= 100)
					continue;

				if (dash.gain < -maxSpeedLoss) {
					c = Chain();
					continue;
				}

				if (dash.gain < minGain)
					continue;

				// Half a step of slack so float accumulation can't drop a dash landing exactly on the window
				bool linked = c.count > 0 && c.timeSinceDash <= window + state.deltaTime * 0.5f;
				float dashTimeFrac = RS_CLAMP(1 - RS_CLAMP(c.timeSinceDash-0.25f, 0.f, 1.f), 0.f, 1.f);
				/*if (linked)
					std::cout << "Frac: " << dashTimeFrac << " time: " << c.timeSinceDash << "\n";*/
				//std::cout << c.timeSinceDash << "\n";
				c.count = linked ? c.count + 1 : 1;
				c.timeSinceDash = 0;

				float chainFrac = RS_MIN(c.count - 1, maxChain) / (float)maxChain;
				float speedFrac = RS_MAX(RS_CLAMP(dash.speed / CommonValues::CAR_MAX_SPEED, 0, 1), RS_CLAMP(dash.gain/500.f, 0.f, 1.f));
				rewards[i] = chainFrac * speedFrac * dashTimeFrac;
			}
		}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (player.index < 0 || player.index >= (int)rewards.size())
				return 0;
			return rewards[player.index];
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


	class PossessionReward : public Reward {
	private:
		// 600 ticks = 5s, the furthest TimeToBall ever samples
		static constexpr int PRED_TICKS = 600;
		// The arena's shared tracker (GameState::ballPred). ownBpt only exists for
		// GameStates made without an EnvSet (tests/benches)
		BallPredTracker* bpt = nullptr;
		std::unique_ptr<BallPredTracker> ownBpt;
		float minBlue = 9999.f;
		float minOrange = 9999.f;
		float timeSinceTouch = 1.f;
		int stepInterval = 1;
		int stepCount = 0;
		bool hasComputed = false;
		uint32_t computeCount = 0; // Picks which team sweeps first, runs on across resets
		float timeWithPos = 0.f;
		int lastTeam = -1;
		float timeFrac = 0.f;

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
		float TimeToBall(const Player& player, float cap = 9999.f, float decideAt = -1.f) {
			// Ball radius + car nose: contact happens at roughly this center distance
			constexpr float BALL_TOUCH_REACH = 150;

			EstimateCar car;
			car.pos = player.pos;
			car.vel = player.vel;
			car.forward = player.rotMat.forward;
			car.boost = player.boost;
			car.airborne = !player.isOnGround;
			car.canDoubleJump = player.HasFlipOrJump();

			// The scan itself lives in TimeToPos.h (timeToBallScan) so benches test the
			// exact code that runs here; this only supplies the cached ball predictions
			struct PredView {
				PossessionReward* self;
				Vec SamplePos(int i) { return self->GetPredSample(i).pos; }
				Vec PosAtTime(float sec) { return self->bpt->GetBallStateForTime(sec).pos; }
			} view{ this };
			return timeToBallScan(car, view, SAMPLE_TICKS, NUM_SAMPLES, cap, BALL_TOUCH_REACH, decideAt);
		}

		public:
			// stepInterval > 1 skips the TimeToBall sweep on some steps and reuses the
			// previous values, making the possession signal slightly stale but halving
			// the cost at 2. 1 (default) computes it every step
			PossessionReward(int stepInterval = 1)
				: stepInterval(RS_MAX(stepInterval, 1)) {};
			virtual void Reset(const GameState& state) override {
				// Compute fresh on the first step after any (re)spawn
				stepCount = 0;
				hasComputed = false;
				timeWithPos = 0.f;
				lastTeam = -1;
				if (state.ballPred) {
					bpt = state.ballPred;
				} else {
					if (!ownBpt)
						ownBpt = std::make_unique<BallPredTracker>(state.lastArena, PRED_TICKS);
					bpt = ownBpt.get();
				}
			}

			virtual int GetBallPredTicks() override { return PRED_TICKS; }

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
				lastTeam = -1;
				return;
			}

			bpt->UpdatePredFromArena(state.lastArena);

			memset(predSampled, 0, sizeof(predSampled));

			// One team sweeps first (each player capped at their team's running minimum),
			// then the other sweeps capped just above the first team's minimum, which
			// does far less work. The cap can hide a rare arrival that a full scan would
			// find, so the colours take turns going first and neither is favoured
			const Team firstTeam = (computeCount++ % 2) ? Team::BLUE : Team::ORANGE;

			float firstMin = 9999.f;
			for (const Player& player : state.players)
				if (player.team == firstTeam && !player.isDemoed)
					firstMin = RS_MIN(firstMin, TimeToBall(player, firstMin));

			// One float above firstMin, so an arrival that ties it still comes back as
			// itself and not as a capped lower bound: a tie gives neither team possession.
			// The second team only has to be placed below, at or above firstMin, so its
			// minimum is an upper bound when it wins and 9999 when it loses
			const float tieCap = std::nextafter(firstMin, 10000.f);
			float secondMin = 9999.f;
			for (const Player& player : state.players)
				if (player.team != firstTeam && !player.isDemoed) {
					float time = TimeToBall(player, RS_MIN(tieCap, secondMin), firstMin);
					if (time <= firstMin)
						secondMin = RS_MIN(secondMin, time);
				}

			minOrange = (firstTeam == Team::ORANGE) ? firstMin : secondMin;
			minBlue = (firstTeam == Team::ORANGE) ? secondMin : firstMin;

			const int nowTeam = minOrange < minBlue ? (int)Team::ORANGE
				: minBlue < minOrange ? (int)Team::BLUE : -1;

			// Computes are stepInterval steps apart
			timeWithPos = (nowTeam == lastTeam) ? timeWithPos + state.deltaTime * stepInterval : state.deltaTime;
			lastTeam = nowTeam;
			timeFrac = RS_CLAMP(powf(timeWithPos / 3.f, 2), 0.f, 1.f);
		}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (state.ball.vel.IsZero() || state.ball.pos.z == 0) {
				return 0;
			}

			float reward = 0;
			//std::cout << "minBlue: " << minBlue << ", minOrange: " << minOrange << "\n";
			if (player.team == Team::ORANGE) {
				reward = minOrange < minBlue ? 1 : 0;
			}
			else {
				reward = minBlue < minOrange ? 1 : 0;
			}

			return reward;
		}
	};

	// Bouncy air dribble reward (rlgym's AerialDistanceReward, reworked)
	// Each car keeps its own chain of airborne touches:
	// - Chain start (first touch with the car above RAMP_HEIGHT): heightScale * (carZ + ballZ - 2*RAMP_HEIGHT)
	// - Each later touch pays distanceScale * (car + ball distance travelled since the previous touch) * direction,
	//   direction in [0, 1]: 1 = ball moved straight at the opponent goal, 0.5 = sideways, 0 = at own goal
	// - Anti-glue: a touch only pays if the ball was free since the previous touch for at least minTouchGap
	//   seconds AND got at least minSeparation uu away from the car (center to center) in that time.
	//   Every touch, paid or not, starts a new segment, so distance covered while the ball sits on the
	//   nose is thrown away. A glued ball (touching every step) never pays past the chain start
	// - The chain ends when the car drops below RAMP_HEIGHT, or when any other car touches the ball
	//   (the toucher then starts its own new chain, getting the chain-start reward)
	// Everything is computed in PreStep(), so the result doesn't depend on player order
	class AerialDistanceReward : public Reward {
	public:
		float heightScale, distanceScale, minTouchGap, minSeparation;

		struct Chain {
			bool active = false;
			float timeSinceTouch = 0; // Ball-free time since the previous touch
			float maxSeparation = 0;  // Furthest the ball got from the car since the previous touch
			float carDist = 0, ballDist = 0;
			Vec lastTouchBallPos = {};
			// Gap/separation the most recent chained touch had (for debugging/visualizing)
			float lastGap = 0, lastSeparation = 0;
		};

	private:
		std::vector<Chain> chains;
		std::vector<Vec> lastCarPos;
		std::vector<float> rewards;
		Vec lastBallPos = {};
		bool hasLastBallPos = false;

		static float CosineSimilarity(const Vec& a, const Vec& b) {
			return a.Normalized().Dot(b.Normalized()); // Normalized() returns 0 for zero vectors
		}

	public:
		AerialDistanceReward(float heightScale, float distanceScale, float minTouchGap = 0.3f, float minSeparation = 250.f)
			: heightScale(heightScale), distanceScale(distanceScale), minTouchGap(minTouchGap), minSeparation(minSeparation) {}

		virtual void Reset(const GameState& state) override {
			chains.assign(state.players.size(), Chain());
			lastCarPos.resize(state.players.size());
			for (size_t i = 0; i < state.players.size(); i++)
				lastCarPos[i] = state.players[i].pos;
			rewards.assign(state.players.size(), 0);
			lastBallPos = state.ball.pos;
			hasLastBallPos = true;
		}

		virtual void PreStep(const GameState& state) override {
			size_t n = state.players.size();
			if (chains.size() != n) {
				chains.assign(n, Chain());
				lastCarPos.resize(n);
				for (size_t i = 0; i < n; i++)
					lastCarPos[i] = state.players[i].pos;
			}
			rewards.assign(n, 0);

			Vec ballPos = state.ball.pos;
			float ballStep = hasLastBallPos ? ballPos.Dist(lastBallPos) : 0;

			int numTouchers = 0;
			for (auto& p : state.players)
				numTouchers += p.ballTouchedStep;

			for (size_t i = 0; i < n; i++) {
				const Player& p = state.players[i];
				Chain& c = chains[i];
				bool touched = p.ballTouchedStep;
				bool otherTouched = numTouchers > (touched ? 1 : 0);

				if (p.pos.z < CommonValues::RAMP_HEIGHT || (otherTouched && !touched)) {
					// Landed, or someone else touched the ball: this car's chain is over
					c.active = false;
				} else if (touched && (!c.active || otherTouched)) {
					// New chain (first air touch, or a touch shared with another car this step)
					c = Chain();
					c.active = true;
					c.lastTouchBallPos = ballPos;
					rewards[i] = heightScale * RS_MAX(p.pos.z + ballPos.z - 2 * CommonValues::RAMP_HEIGHT, 0.f);
				} else if (c.active && !p.isOnGround) {
					c.carDist += p.pos.Dist(lastCarPos[i]);
					c.ballDist += ballStep;

					if (touched) {
						c.lastGap = c.timeSinceTouch;
						c.lastSeparation = c.maxSeparation;
						if (c.timeSinceTouch >= minTouchGap && c.maxSeparation >= minSeparation) {
							bool blue = p.team == Team::BLUE;
							Vec oppGoal = blue ? CommonValues::ORANGE_GOAL_BACK : CommonValues::BLUE_GOAL_BACK;
							Vec ownGoal = blue ? CommonValues::BLUE_GOAL_BACK : CommonValues::ORANGE_GOAL_BACK;
							Vec ballMove = ballPos - c.lastTouchBallPos;

							float direction = 0.5f + 0.25f * (
								CosineSimilarity(oppGoal - c.lastTouchBallPos, ballMove) -
								CosineSimilarity(ownGoal - c.lastTouchBallPos, ballMove)
							);

							rewards[i] = distanceScale * (c.carDist + c.ballDist) * direction;
						}

						// Paid or not, start a new segment
						c.carDist = c.ballDist = 0;
						c.timeSinceTouch = 0;
						c.maxSeparation = 0;
						c.lastTouchBallPos = ballPos;
					} else {
						c.timeSinceTouch += state.deltaTime;
						c.maxSeparation = RS_MAX(c.maxSeparation, p.pos.Dist(ballPos));
					}
				}

				lastCarPos[i] = p.pos;
			}

			lastBallPos = ballPos;
			hasLastBallPos = true;
		}

		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) override {
			if (player.index < 0 || player.index >= (int)rewards.size())
				return 0;
			return rewards[player.index] / CommonValues::BACK_WALL_Y;
		}

		const Chain& GetChain(int playerIndex) const { return chains[playerIndex]; }
	};

	class AirTouchReward : public Reward {
	public:
		virtual float GetReward(const Player& player, const GameState& state, bool isFinal) {
			if (player.ballTouchedStep) {
				if (player.pos.z >= 150) {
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