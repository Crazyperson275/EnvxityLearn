#pragma once
#include "Reward.h"
#include <vector>

// Air dribbles
namespace RLGC {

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
}
