"""轻量性能分析工具"""

import time
from collections import defaultdict


class Profiler:
    """模块级耗时统计"""
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.timers = defaultdict(list)
        self._current = None
        self._start = None
    
    def start(self, name: str):
        if not self.enabled:
            return
        self._current = name
        self._start = time.time()
    
    def stop(self):
        if not self.enabled or self._current is None:
            return
        elapsed = time.time() - self._start
        self.timers[self._current].append(elapsed)
        self._current = None
    
    def summary(self) -> dict:
        """返回各模块平均耗时 (ms)"""
        avg = {}
        for name, times in self.timers.items():
            avg[name] = (sum(times) / len(times)) * 1000  # ms
        return avg
    
    def reset(self):
        self.timers.clear()
        self._current = None
        self._start = None
    
    def log_report(self, logger) -> str:
        """输出分析报告"""
        avg = self.summary()
        total = sum(avg.values())
        lines = ["=== Profiler Report ==="]
        lines.append(f"{'Module':<30} {'Avg (ms)':<12} {'% of Total':<12}")
        lines.append("-" * 54)
        for name, ms in sorted(avg.items(), key=lambda x: -x[1]):
            pct = (ms / total * 100) if total > 0 else 0
            lines.append(f"{name:<30} {ms:<12.2f} {pct:<12.1f}")
        lines.append(f"{'Total':<30} {total:<12.2f} {'100.0':<12}")
        return "\n".join(lines)
