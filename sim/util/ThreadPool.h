#pragma once
#include "Framework.h"
#include <exception>
#include <mutex>

#include "thread_pool.h"

namespace RLGC {
	// Modified version of https://stackoverflow.com/questions/26516683/reusing-thread-in-loop-c
	struct ThreadPool {

		dp::thread_pool<>* _tp;
		std::mutex _errMutex;
		std::exception_ptr _firstError;

		ThreadPool() {
			_tp = new dp::thread_pool();
		}

		explicit ThreadPool(unsigned int numThreads) {
			_tp = new dp::thread_pool(numThreads);
		}

		RG_NO_COPY(ThreadPool);

		~ThreadPool() {
			delete _tp;
		}

		template <typename Function, typename... Args> requires std::invocable<Function, Args...>
		void StartJobAsync(Function&& func, Args &&...args) {
			// The pool swallows exceptions from detached tasks, which used to leave the
			// rest of a job's arena range stale with training carrying on. Capture the
			// first one here and rethrow it from WaitUntilDone() on the calling thread
			_tp->enqueue_detach([this, f = std::forward<Function>(func), ...a = std::forward<Args>(args)]() mutable {
				try {
					std::invoke(f, a...);
				} catch (...) {
					std::lock_guard<std::mutex> lock(_errMutex);
					if (!_firstError)
						_firstError = std::current_exception();
				}
			});
		}

		void StartBatchedJobs(std::function<void(int)> func, int num, bool async) {

			// A few ranges per thread instead of one: on hybrid CPUs (fast + slow cores,
			// like Intel P/E) equal per-thread ranges stall every batch on the slowest
			// worker, while finer ranges let fast workers drain the queue and even out.
			// One range per index was also tried and was slower (queue contention).
			constexpr int RANGES_PER_THREAD = 4;
			int numJobs = RS_MIN(num, GetNumThreads() * RANGES_PER_THREAD);
			for (int job = 0; job < numJobs; job++) {
				int start = num * job / numJobs, end = num * (job + 1) / numJobs;
				StartJobAsync([func, start, end] {
					for (int i = start; i < end; i++)
						func(i);
				});
			}

			if (!async)
				WaitUntilDone();
		}

		// Rethrows the first exception a job raised since the last wait
		void WaitUntilDone() {
			_tp->wait_for_tasks();

			std::exception_ptr error;
			{
				std::lock_guard<std::mutex> lock(_errMutex);
				std::swap(error, _firstError);
			}
			if (error)
				std::rethrow_exception(error);
		}

		int GetNumThreads() const {
			return _tp->size();
		}
	};

	extern ThreadPool g_ThreadPool;
}