"""One prescribed obstacle movement, driven only by simulation time."""
import math

MANUAL_RATE = 0.25  # simulated seconds per wall-clock second


class ObstacleMotion:
    def __init__(self, start, end, duration):
        if duration <= 0:
            raise ValueError("Motion duration must be positive")
        self.start = tuple(float(v) for v in start)
        self.end = tuple(float(v) for v in end)
        self.duration = float(duration)
        self.mode = "hold"
        self.trigger_phase = "LIFT"
        self.trigger_seconds = None
        self.trigger_source = None
        self.actual_trigger_phase = None
        self.completed_seconds = None
        self.progress = 0.0

    def arm(self, mode, phase):
        if mode not in ("hold", "manual", "automatic") or phase not in ("LIFT", "APPROACH_PLACE"):
            raise ValueError("Unknown motion trigger")
        self.mode, self.trigger_phase = mode, phase

    def trigger(self, seconds, phase, source):
        if self.trigger_seconds is not None or self.mode == "hold" or math.dist(self.start, self.end) < 1e-5:
            return False
        if source != self.mode:
            return False
        self.trigger_seconds = float(seconds)
        self.trigger_source = source
        self.actual_trigger_phase = phase
        return True

    def maybe_trigger(self, seconds, phase):
        if self.mode == "automatic" and phase == self.trigger_phase:
            return self.trigger(seconds, phase, "automatic")
        return False

    def target(self, seconds):
        if self.trigger_seconds is None:
            return self.start
        self.progress = min(1.0, max(0.0, (seconds - self.trigger_seconds) / self.duration))
        if self.progress >= 1 and self.completed_seconds is None:
            self.completed_seconds = float(seconds)
        return tuple(a + self.progress * (b - a) for a, b in zip(self.start, self.end))

    def snapshot(self):
        at_end = math.dist(self.start, self.end) < 1e-5
        status = ("already_at_end" if at_end else "held" if self.mode == "hold" else
                  "waiting" if self.trigger_seconds is None else "arrived" if self.progress >= 1 else "moving")
        return {"revision": "kinematic-v4", "mode": self.mode, "status": status,
                "trigger_phase": self.trigger_phase, "actual_trigger_phase": self.actual_trigger_phase,
                "trigger_seconds": self.trigger_seconds, "trigger_source": self.trigger_source,
                "completed_seconds": self.completed_seconds, "progress": self.progress,
                "start_xyz_m": self.start, "end_xyz_m": self.end, "duration_seconds": self.duration,
                "speed_m_s": math.dist(self.start, self.end) / self.duration}
