#!/usr/bin/env python3
"""计时工具：记录每次调用的耗时，最后汇总 avg / min / max。"""

import time
from collections import defaultdict


class Timer:
    """多阶段计时器。"""

    def __init__(self):
        self._records = defaultdict(list)

    def add(self, name, elapsed_ms):
        self._records[name].append(elapsed_ms)

    def record(self, name):
        """上下文管理器，自动记录阶段耗时 (ms)。"""
        return _RecordCtx(self, name)

    def summary(self):
        """返回 {name: (avg, min, max)} dict。"""
        result = {}
        for name, times in self._records.items():
            result[name] = (
                sum(times) / len(times),
                min(times),
                max(times),
            )
        return result

    def print(self):
        """打印汇总。"""
        print(f"\n{'='*60}")
        print("Timing Summary (ms)")
        print(f"{'='*60}")
        for name, times in sorted(self._records.items()):
            avg = sum(times) / len(times)
            print(f"  {name:20s}  calls={len(times):5d}  "
                  f"avg={avg:7.2f}  min={min(times):7.2f}  max={max(times):7.2f}")
        print(f"{'='*60}")


class _RecordCtx:
    def __init__(self, timer, name):
        self.timer = timer
        self.name = name
        self._t0 = None

    def __enter__(self):
        self._t0 = time.perf_counter()

    def __exit__(self, *args):
        elapsed = (time.perf_counter() - self._t0) * 1000.0
        self.timer.add(self.name, elapsed)
