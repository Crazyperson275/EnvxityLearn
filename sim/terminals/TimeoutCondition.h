#pragma once
#include "TerminalCondition.h"

namespace RLGC {
	// Ends the episode after a fixed amount of game time (seconds), regardless of touches
	class TimeoutCondition : public TerminalCondition {
	public:

		float timeElapsed = 0;
		float maxTime;

		TimeoutCondition(float maxTime) : maxTime(maxTime) {
		}

		virtual void Reset(const GameState& initialState) {
			timeElapsed = 0;
		};

		virtual bool IsTerminal(const GameState& currentState) {
			timeElapsed += currentState.deltaTime;
			//std::cout << "Time elapsed: " << timeElapsed << " / " << maxTime << std::endl;
			return timeElapsed >= maxTime;
		}

		virtual bool IsTruncation() {
			return true;
		}
	};
}
