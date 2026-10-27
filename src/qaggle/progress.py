"""Progress tracking (TTY + headless friendly), adapted from quantum-circuit harness."""

from __future__ import annotations

import sys
import time
from typing import Any


def format_duration(seconds: float) -> str:
    if seconds < 0 or not (seconds < float("inf")):
        return "--:--"
    total_sec = int(round(seconds))
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


class ProgressBar:
    def __init__(
        self,
        total: int,
        desc: str = "Processing",
        phase: str = "",
        unit: str = "it",
        bar_length: int = 30,
        stream=None,
        min_interval_sec: float = 0.25,
        log_interval_pct: float = 10.0,
    ):
        self.total = max(1, total)
        self.desc = desc
        self.phase = phase
        self.unit = unit
        self.bar_length = bar_length
        self.stream = stream or sys.stdout
        self.min_interval_sec = min_interval_sec
        self.log_interval_pct = log_interval_pct
        self.start_time = time.monotonic()
        self.last_update_time = 0.0
        self.last_logged_pct = -1.0
        self.current = 0
        self.closed = False
        self.is_tty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self.extra_info: dict[str, Any] = {}

    def update(self, n: int = 1, **kwargs):
        self.current = min(self.total, self.current + n)
        if kwargs:
            self.extra_info.update(kwargs)
        now = time.monotonic()
        pct = (self.current / self.total) * 100.0
        should_render = False
        if self.is_tty:
            if now - self.last_update_time >= self.min_interval_sec or self.current >= self.total:
                should_render = True
        else:
            if (pct - self.last_logged_pct >= self.log_interval_pct) or self.current >= self.total:
                should_render = True
                self.last_logged_pct = pct
        if should_render:
            self._render(now, pct)
            self.last_update_time = now

    def _render(self, now: float, pct: float):
        elapsed = now - self.start_time
        rate = self.current / elapsed if elapsed > 0.001 else 0.0
        remaining = (self.total - self.current) / rate if rate > 0 else 0.0
        filled = int(round(self.bar_length * self.current / self.total))
        bar = "█" * filled + "░" * (self.bar_length - filled)
        phase_tag = f"[{self.phase}] " if self.phase else ""
        line = (
            f"{phase_tag}{self.desc}: |{bar}| {pct:5.1f}% "
            f"({self.current}/{self.total} {self.unit}) "
            f"Elapsed: {format_duration(elapsed)} ETA: {format_duration(remaining)} "
            f"{rate:.1f} {self.unit}/s"
        )
        if self.extra_info:
            line += " " + " ".join(f"{k}={v}" for k, v in self.extra_info.items())
        line += "\n"
        self.stream.write(line)
        self.stream.flush()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.current < self.total:
            self.current = self.total
            self._render(time.monotonic(), 100.0)


class PhaseTracker:
    def __init__(self, total_phases: int, pipeline_name: str = "Pipeline"):
        self.total_phases = total_phases
        self.pipeline_name = pipeline_name
        self.start = time.monotonic()

    def start_phase(self, idx: int, title: str):
        print(f"\n[PHASE {idx}/{self.total_phases}] :: {title}", flush=True)
        self._t0 = time.monotonic()

    def end_phase(self, msg: str = ""):
        dt = time.monotonic() - self._t0
        print(f"  done in {format_duration(dt)} {msg}", flush=True)
