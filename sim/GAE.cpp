#include "GAE.h"
#include "terminals/TerminalCondition.h"

float RLGC::GAE::Compute(
	int numRows, const float* rews, const int8_t* terminals, const float* values, const float* truncValues,
	float* outAdvantages, float* outReturns,
	float gamma, float lambda, float returnStd, float clipRange) {

	if (numRows > 0 && terminals[numRows - 1] == TerminalType::NOT_TERMINAL)
		RG_ERR_CLOSE("GAE: last row isn't terminal, episodes must be complete");

	float prevLambda = 0, prevRet = 0;
	float totalRew = 0, totalClippedRew = 0;

	for (int step = numRows - 1; step >= 0; step--) {
		uint8_t terminal = terminals[step];
		float done = terminal == TerminalType::NORMAL;
		float trunc = terminal == TerminalType::TRUNCATED;

		float curReward;
		if (returnStd != 0) {
			curReward = rews[step] / returnStd;
			totalRew += fabsf(curReward);

			// We only clip if returns are standardized
			if (clipRange > 0)
				curReward = RS_CLAMP(curReward, -clipRange, clipRange);

			totalClippedRew += fabsf(curReward);
		} else {
			curReward = rews[step];
			totalRew += fabsf(curReward);
		}

		float nextValPred;
		if (trunc) {
			nextValPred = truncValues[step];
		} else if (done) {
			nextValPred = 0;
		} else {
			nextValPred = values[step + 1];
		}

		float predReturn = curReward + gamma * nextValPred * (1 - done);
		float delta = predReturn - values[step];
		// Returns stay on the RAW reward scale (only the advantage stream above is
		// standardized): they feed the running returnStd estimate, and feeding them
		// already-standardized returns would make that estimate oscillate
		// (D_{n+1} = C*s/D_n has a two-cycle) instead of settling (D_{n+1} = C*s).
		// A truncated episode bootstraps from its truncation value here, like the
		// advantage stream does - truncValues predicts on the standardized scale,
		// so it's converted back with returnStd (raw as-is when standardization is
		// off, i.e. returnStd == 0 - multiplying by it would zero the bootstrap)
		float truncReturn = returnStd != 0 ? truncValues[step] * returnStd : truncValues[step];
		float curReturn = rews[step] + (1 - done) * gamma * (trunc ? truncReturn : prevRet);
		outReturns[step] = curReturn;

		prevLambda = delta + gamma * lambda * (1 - done) * (1 - trunc) * prevLambda;
		outAdvantages[step] = prevLambda;

		prevRet = curReturn;
	}

	// Clipping only runs when returns are standardized; without it report "nothing
	// clipped" instead of ~100%
	if (returnStd == 0)
		return 0;

	return (totalRew - totalClippedRew) / RS_MAX(totalRew, 1e-7f);
}
