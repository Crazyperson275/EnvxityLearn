#pragma once
#include "AdvancedObs.h"

namespace RLGC {
	// AdvancedObs layout (everything AdvancedObs has) with DefaultObsPadded's fixed-size
	// player slots, plus extra derived features.
	//
	// Flat layout: [advanced header][ball extras][self advanced block][self extras]
	//         then (maxPlayers-1) teammate slots, then maxPlayers opponent slots, each slot being
	//         [present flag][advanced block][extras]. Empty slots are all zeros (flag 0).
	//         Teammate and opponent slots are randomly shuffled each call to prevent slot bias
	//         (shuffleSlots = false turns that off, e.g. for deterministic debugging).
	//         ballPred appends 5 x [pos, vel, car-local pos] predicted ball samples at the end.
	//
	// Attention layout (attention = true, for ppo.attention): a query then tokens
	//   query: [prevAction][boost pads][self block (AddPlayerToObs)]
	//   token: [type one-hot (BALL, BALLPRED, TEAMMATE, OPPONENT)][payload, PLAYER_BLOCK][self-relative local pos, vel]
	//     ball:     payload = ball pos/vel/angVel + ball extras, zero padded
	//     ballpred: payload = every sample's pos, vel (5 x 6), then every sample's car-local pos (5 x 3);
	//               self-relative = the first sample (one token, only with ballPred)
	//     player:   payload = AddPlayerToObs block
	//   order: [ball][ballpred][teammates (maxPlayers-1)][opponents (maxPlayers)], missing
	//   players are all-zero tokens (the encoder masks those), no shuffle (no positional encoding)
	//
	// learn/obsadapters.py's ENVIXITY_* / ATTN_* constants mirror these layouts, keep them in sync
	// Extras (all in the team-relative frame, i.e. inverted for orange):
	//   ball:   speed, height, ball->own goal and ball->opp goal in unit direction + distance
	//   player: speed, supersonic, isFlipping, airTime, local dir+dist to ball,
	//           closing speed toward ball, local dir to opp goal, local dir to own goal
	class EnvixityObsPadded : public AdvancedObs {
	public:
		enum TokenType { BALL, BALLPRED, TEAMMATE, OPPONENT, TOKEN_TYPE_AMOUNT };

		constexpr static int
			BALL_EXTRAS = 2 + 2 * 4,
			PLAYER_EXTRAS = 4 + 4 + 1 + 4 + 3, // speed/supersonic/flipping/airTime, ball dir+dist, closing speed, attack goal dir+dist, own goal dir
			PLAYER_BLOCK = PLAYER_BLOCK_SIZE + PLAYER_EXTRAS,
			SELF_REL = 6,
			PRED_FEATS = 9; // Flat: pos, vel, car-local pos per sample
		static constexpr int PRED_SAMPLE_TICKS[] = { 30, 60, 120, 180, 240 }; // Same as GalactusObs
		constexpr static int PRED_SAMPLES = 5;
		static_assert(PRED_SAMPLES * 9 == PLAYER_BLOCK, "the ballpred token's payload is 5 x (pos, vel, car-local pos)");

		int maxPlayers;
		bool shuffleSlots, ballPred, attention;

		EnvixityObsPadded(int maxPlayers, bool shuffleSlots = true, bool ballPred = false, bool attention = false)
			: maxPlayers(maxPlayers), shuffleSlots(shuffleSlots), ballPred(ballPred), attention(attention) {}

		virtual std::string GetVersion() override {
			// envixityattn:2 was ballPred as 5 tokens
			return attention ? (ballPred ? "envixityattn:3" : "envixityattn:1") : (ballPred ? "envixityobspadded:2" : "envixityobspadded:1");
		}

		virtual int GetBallPredTicks() override { return ballPred ? PRED_SAMPLE_TICKS[PRED_SAMPLES - 1] + 1 : 0; }
		virtual int GetQuerySize() override {
			return attention ? Action::ELEM_AMOUNT + CommonValues::BOOST_LOCATIONS_AMOUNT + PLAYER_BLOCK : 0;
		}
		virtual int GetTokenSize() override { return attention ? TOKEN_TYPE_AMOUNT + PLAYER_BLOCK + SELF_REL : 0; }

		virtual void AddPlayerToObs(FList& obs, const Player& player, bool inv, const PhysState& ball) override;

		virtual FList BuildObs(const Player& player, const GameState& state) override;
		virtual void BuildObsInto(const Player& player, const GameState& state, FList& out) override;

	protected:
		std::vector<FList> teammateSlots, opponentSlots;

		void BuildAttentionObs(const Player& player, const GameState& state, FList& obs);
		// Updates the shared tracker and returns it (errors out when the EnvSet has none)
		BallPredTracker* GetPred(const GameState& state);
	};
}
