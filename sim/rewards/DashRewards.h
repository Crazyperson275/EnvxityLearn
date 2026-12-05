#pragma once
#include "Reward.h"
#include <vector>

// Wavedash, walldash and chain dash rewards, sharing one dash detector
namespace RLGC {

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
}
