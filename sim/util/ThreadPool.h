#pragma once
#include "Framework.h"
#include <atomic>
#include <exception>
#include <functional>
#include <memory>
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

			// One job per thread, each claiming the next index from a shared counter until
			// none are left. Balances hybrid CPUs (fast + slow cores, like Intel P/E) per
			// index, without the per-range enqueues and the dp pool's mutex-locked steal
			// loop that idle workers spun in while fixed ranges were still queued
			struct Batch {
				std::function<void(int)> func;
				std::atomic<int> next = 0;
			};
			auto batch = std::make_shared<Batch>();
			batch->func = std::move(func);
			int numJobs = RS_MIN(num, GetNumThreads());
			for (int job = 0; job < numJobs; job++) {
				StartJobAsync([batch, num] {
					for (int i; (i = batch->next.fetch_add(1, std::memory_order_relaxed)) < num;)
						batch->func(i);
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