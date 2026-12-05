#pragma once
#include "Reward.h"
#include "TimeToPos.h"
#include "../rocketsim/BallPredTracker.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

// Which team can get to the ball first
namespace RLGC {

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
}
