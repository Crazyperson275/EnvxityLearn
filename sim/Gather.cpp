#include "Gather.h"

#include <atomic>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <vector>

// MSVC compiles these intrinsics anywhere, GCC/Clang need them enabled per function
#if defined(__GNUC__)
#define F16C_TARGET __attribute__((target("avx,f16c")))
#else
#define F16C_TARGET
#endif

namespace {
	// Runs fn(t) for every timestep on numThreads threads (the caller is one of them).
	// Deliberately not g_ThreadPool: this runs while the envs are stepping on it, and
	// WaitUntilDone() would wait for both sides' jobs. Threads are started per call,
	// which is negligible against a gather done once per iteration
	template<typename Fn>
	void ForSteps(size_t numSteps, int numThreads, Fn&& fn) {
		std::atomic<size_t> next{ 0 };
		auto work = [&] {
			for (size_t t; (t = next++) < numSteps;)
				fn(t);
		};
		std::vector<std::thread> threads;
		for (int i = 1; i < numThreads; i++)
			threads.emplace_back(work);
		work();
		for (auto& thread : threads)
			thread.join();
	}
}

F16C_TARGET void RLGC::Gather::ToHalf(const float* src, uint16_t* dst, size_t n) {
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
		_mm_storeu_si128((__m128i*)(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
	for (; i < n; i++)
		dst[i] = (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(src[i]), _MM_FROUND_TO_NEAREST_INT), 0);
}

void RLGC::Gather::Rows(
	const void* const* steps, size_t numSteps, const int64_t* order, const int64_t* bounds,
	const int64_t* playerIdx, size_t rowBytes, void* out, int numThreads) {

	ForSteps(numSteps, numThreads, [&](size_t t) {
		const char* src = (const char*)steps[t];
		for (int64_t k = bounds[t]; k < bounds[t + 1]; k++) {
			int64_t row = order[k];
			memcpy((char*)out + row * rowBytes, src + playerIdx[row] * rowBytes, rowBytes);
		}
	});
}

void RLGC::Gather::RowsToHalf(
	const float* const* steps, size_t numSteps, const int64_t* order, const int64_t* bounds,
	const int64_t* playerIdx, size_t width, uint16_t* out, int numThreads) {

	ForSteps(numSteps, numThreads, [&](size_t t) {
		for (int64_t k = bounds[t]; k < bounds[t + 1]; k++) {
			int64_t row = order[k];
			ToHalf(steps[t] + playerIdx[row] * width, out + row * width, width);
		}
	});
}
