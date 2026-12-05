#pragma once
#include <cstddef>
#include <cstdint>

namespace RLGC {
	// Gathers rows out of per-timestep arrays, for Learner.takeEpisodes():
	// for every timestep t and every k in [bounds[t], bounds[t + 1]), output row order[k]
	// is row playerIdx[order[k]] of steps[t]
	namespace Gather {
		// Copies rows of rowBytes bytes
		void Rows(
			const void* const* steps, size_t numSteps, const int64_t* order, const int64_t* bounds,
			const int64_t* playerIdx, size_t rowBytes, void* out, int numThreads);

		// n fp32 values to fp16, on the calling thread
		void ToHalf(const float* src, uint16_t* dst, size_t n);

		// Same, converting fp32 rows to fp16 (round to nearest even, like numpy). Needs F16C
		void RowsToHalf(
			const float* const* steps, size_t numSteps, const int64_t* order, const int64_t* bounds,
			const int64_t* playerIdx, size_t width, uint16_t* out, int numThreads);
	}
}
