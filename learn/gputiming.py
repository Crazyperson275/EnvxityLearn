"""GPU phase timing and host run-ahead bounds."""
import torch


# Per-phase GPU timing without extra syncs: mark(name) records a CUDA event and
# books the time since the previous mark under `name`. Durations are only read in
# collect(), after the caller's own sync, so timing never stalls the pipeline.
# No-op off CUDA
#
# throttle=True (overlapped collect/learn) also bounds how far the host runs ahead
# of the GPU: each mark first waits for the previous mark's event, so at most one
# phase is queued beyond the one executing. With an unbounded queue (the host
# enqueues a whole learn pass in milliseconds) the collector's small high-priority
# inference replays wait behind the queued learner work regardless of stream
# priority (measured on a WDDM GPU: ~0.8ms per replay with a bounded queue vs
# ~90ms unbounded), which stalled collection for the entire learn phase
class PhaseTimer:
    def __init__(self, device, throttle=False):
        self.enabled = device.type == "cuda"
        self.throttle = throttle and self.enabled
        self.marks = []
        if self.enabled:
            # blocking: a throttled wait sleeps instead of spinning a core the
            # collector's env thread pool needs
            self.last = torch.cuda.Event(enable_timing=True, blocking=self.throttle)
            self.last.record()

    def mark(self, name):
        if not self.enabled:
            return
        if self.throttle:
            self.last.synchronize()
        event = torch.cuda.Event(enable_timing=True, blocking=self.throttle)
        event.record()
        self.marks.append((name, self.last, event))
        self.last = event

    def collect(self, report, prefix="Timing/"):
        if not self.enabled or not self.marks:
            return
        self.last.synchronize()
        totals = {}
        for name, start, end in self.marks:
            totals[name] = totals.get(name, 0) + start.elapsed_time(end) / 1000
        for name, secs in totals.items():
            report[prefix + name] = secs
        self.marks = []


# Same run-ahead bound as PhaseTimer(throttle=True), for chunk loops without marks
# (value passes, post-update eval): each tick waits for the previous tick's work
class GPURunAhead:
    def __init__(self, enabled):
        self.enabled = enabled
        self.prev = None

    def tick(self):
        if not self.enabled:
            return
        if self.prev is not None:
            self.prev.synchronize()
        self.prev = torch.cuda.Event(blocking=True)  # Sleeps, see PhaseTimer
        self.prev.record()
