#include "ThreadPool.h"

#include <cstdlib>
#include <thread>

// RLMIND_THREADS overrides the thread count, for containers that report more cores
// than they were given (modal_app.py sets it). Unset = one per hardware thread
static unsigned int GlobalThreadCount() {
	const char* env = std::getenv("RLMIND_THREADS");
	int count = env ? std::atoi(env) : 0;
	return count > 0 ? (unsigned int)count : std::thread::hardware_concurrency();
}

RLGC::ThreadPool RLGC::g_ThreadPool{ GlobalThreadCount() };
