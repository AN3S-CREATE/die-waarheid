"""Unit tests for performance utilities."""

import time

import pytest
from src.performance import (
    BatchProcessor,
    CacheOptimizer,
    MemoryProfiler,
    PerformanceMonitor,
    PerformanceTimer,
    QueryOptimizer,
    performance_context,
    timeit,
)


class TestPerformanceTimer:
    def test_measures_elapsed_time(self):
        with PerformanceTimer("op") as timer:
            time.sleep(0.01)
        assert timer.get_duration() >= 0.01

    def test_duration_set_even_on_exception(self):
        timer = PerformanceTimer("op")
        with pytest.raises(ValueError):
            with timer:
                raise ValueError("x")
        assert timer.duration is not None

    def test_default_duration_is_zero(self):
        assert PerformanceTimer().get_duration() == 0.0


class TestTimeit:
    def test_returns_value_and_preserves_metadata(self):
        @timeit
        def add(a, b):
            """Add numbers."""
            return a + b

        assert add(1, 2) == 3
        assert add.__name__ == "add"
        assert add.__doc__ == "Add numbers."


class TestMemoryProfiler:
    def test_reports_process_memory(self):
        usage = MemoryProfiler.get_memory_usage()
        assert usage["rss_mb"] > 0
        assert usage["vms_mb"] > 0

    def test_profile_memory_decorator(self):
        @MemoryProfiler.profile_memory
        def work():
            return "done"

        assert work() == "done"


class TestPerformanceMonitor:
    def test_metric_statistics(self):
        monitor = PerformanceMonitor()
        for value in (1.0, 2.0, 3.0):
            monitor.record_metric("latency", value, "seconds")

        stats = monitor.get_metric_stats("latency")
        assert stats == {"min": 1.0, "max": 3.0, "avg": 2.0, "count": 3, "total": 6.0}

    def test_unknown_metric_returns_empty(self):
        assert PerformanceMonitor().get_metric_stats("missing") == {}

    def test_get_all_stats_and_reset(self):
        monitor = PerformanceMonitor()
        monitor.record_metric("a", 1)
        monitor.record_metric("b", 2)
        assert set(monitor.get_all_stats()) == {"a", "b"}
        monitor.reset()
        assert monitor.get_all_stats() == {}


class TestBatchProcessor:
    def test_processes_every_item(self):
        processor = BatchProcessor(batch_size=3)
        assert processor.process_batches(list(range(10)), lambda x: x * 2) == [x * 2 for x in range(10)]

    def test_progress_callback_reports_completion(self):
        calls = []
        processor = BatchProcessor(batch_size=4)
        processor.process_batches(
            list(range(10)), lambda x: x, progress_callback=lambda done, total, label: calls.append((done, total))
        )
        assert calls == [(4, 10), (8, 10), (10, 10)]

    def test_performance_report_shape(self):
        processor = BatchProcessor(batch_size=2)
        processor.process_batches([1, 2], lambda x: x)
        report = processor.get_performance_report()
        assert report["batch_size"] == 2
        assert "batch_processing_time" in report["metrics"]
        assert report["uptime_seconds"] >= 0


class TestCacheOptimizer:
    def test_estimate_cache_size(self):
        assert CacheOptimizer.estimate_cache_size(2048, avg_item_size_kb=100) == 200.0

    def test_hit_rate(self):
        assert CacheOptimizer.calculate_cache_hit_rate(8, 2) == 80.0
        assert CacheOptimizer.calculate_cache_hit_rate(0, 0) == 0.0

    def test_should_evict(self):
        assert CacheOptimizer.should_evict(501, 500) is True
        assert CacheOptimizer.should_evict(500, 500) is False


class TestQueryOptimizer:
    def test_estimate_query_time_scales_with_rows_and_complexity(self):
        simple = QueryOptimizer.estimate_query_time(1000, "simple")
        complex_ = QueryOptimizer.estimate_query_time(1000, "complex")
        assert complex_ > simple
        assert QueryOptimizer.estimate_query_time(1000, "unknown") == QueryOptimizer.estimate_query_time(1000, "moderate")

    def test_suggest_index_threshold(self):
        assert QueryOptimizer.suggest_index("t", "c", 0.5) is True
        assert QueryOptimizer.suggest_index("t", "c", 0.05) is False


class TestPerformanceContext:
    def test_yields_timer_with_duration(self):
        with performance_context("ctx") as timer:
            pass
        assert timer.name == "ctx"
        assert timer.get_duration() >= 0
