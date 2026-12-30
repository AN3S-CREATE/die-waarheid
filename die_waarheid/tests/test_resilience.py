"""Unit tests for resilience primitives."""

import time
from datetime import datetime, timedelta

import pytest
from src.resilience import (
    BulkheadPattern,
    CircuitBreaker,
    CircuitState,
    Fallback,
    ResilientExecutor,
    RetryStrategy,
    TimeoutHandler,
)


class TestCircuitBreaker:
    def test_stays_closed_on_success(self):
        breaker = CircuitBreaker("ok", failure_threshold=2)
        assert breaker.call(lambda: "value") == "value"
        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

    def test_opens_after_threshold_failures(self):
        breaker = CircuitBreaker("failing", failure_threshold=2)

        def boom():
            raise RuntimeError("boom")

        for _ in range(2):
            with pytest.raises(RuntimeError):
                breaker.call(boom)

        assert breaker.state == CircuitState.OPEN

    def test_open_circuit_short_circuits(self):
        breaker = CircuitBreaker("short", failure_threshold=1)
        breaker.state = CircuitState.OPEN
        breaker.last_failure_time = datetime.now()

        called = False

        def should_not_run():
            nonlocal called
            called = True
            return "nope"

        assert breaker.call(should_not_run) is None
        assert called is False

    def test_half_open_after_recovery_timeout(self):
        breaker = CircuitBreaker("recover", failure_threshold=1, recovery_timeout=10)
        breaker.state = CircuitState.OPEN
        breaker.last_failure_time = datetime.now() - timedelta(seconds=11)

        assert breaker.call(lambda: "ok") == "ok"
        assert breaker.state == CircuitState.HALF_OPEN

    def test_closes_after_two_half_open_successes(self):
        breaker = CircuitBreaker("recover2", failure_threshold=1, recovery_timeout=1)
        breaker.state = CircuitState.HALF_OPEN

        breaker.call(lambda: 1)
        assert breaker.state == CircuitState.HALF_OPEN
        breaker.call(lambda: 2)
        assert breaker.state == CircuitState.CLOSED

    def test_get_state_reports_fields(self):
        state = CircuitBreaker("report").get_state()
        assert state["name"] == "report"
        assert state["state"] == "closed"


class TestRetryStrategy:
    def test_no_retry_needed(self):
        assert RetryStrategy(max_attempts=3).execute(lambda: 42) == 42

    def test_retries_then_succeeds(self):
        attempts = {"count": 0}

        def flaky():
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise ValueError("not yet")
            return "done"

        strategy = RetryStrategy(max_attempts=3, initial_delay=0.0, jitter=False)
        assert strategy.execute(flaky) == "done"
        assert attempts["count"] == 3

    def test_raises_last_exception_after_exhaustion(self):
        def always_fails():
            raise ValueError("always")

        strategy = RetryStrategy(max_attempts=2, initial_delay=0.0, jitter=False)
        with pytest.raises(ValueError, match="always"):
            strategy.execute(always_fails)

    def test_on_retry_callback(self):
        delays = []

        def flaky():
            raise RuntimeError("x")

        strategy = RetryStrategy(max_attempts=2, initial_delay=0.0, jitter=False)
        with pytest.raises(RuntimeError):
            strategy.execute(flaky, on_retry=lambda attempt, delay, exc: delays.append(attempt))

        assert delays == [1]

    def test_delay_grows_exponentially_and_is_capped(self):
        strategy = RetryStrategy(initial_delay=1.0, exponential_base=2.0, max_delay=3.0, jitter=False)
        assert strategy._calculate_delay(1) == 1.0
        assert strategy._calculate_delay(2) == 2.0
        assert strategy._calculate_delay(10) == 3.0

    def test_jitter_stays_within_bounds(self):
        strategy = RetryStrategy(initial_delay=2.0, jitter=True)
        for _ in range(20):
            assert 1.0 <= strategy._calculate_delay(1) < 3.0


class TestFallback:
    def test_returns_static_value(self):
        assert Fallback("fb").set_value("safe").execute() == "safe"

    def test_calls_fallback_function_with_arguments(self):
        fallback = Fallback("fb").set_function(lambda a, b=0: a + b)
        assert fallback.execute(2, b=3) == 5

    def test_function_takes_priority_over_value(self):
        fallback = Fallback("fb").set_value("value").set_function(lambda: "function")
        assert fallback.execute() == "function"


class TestBulkhead:
    def test_counts_concurrent_calls(self):
        bulkhead = BulkheadPattern("bh", max_concurrent=2)
        assert bulkhead.get_status()["current"] == 0
        bulkhead.execute(lambda: None)
        assert bulkhead.get_status()["current"] == 0

    def test_rejects_when_at_capacity(self):
        bulkhead = BulkheadPattern("bh", max_concurrent=1)

        def reentrant():
            return bulkhead.execute(lambda: "inner")

        with pytest.raises(RuntimeError, match="at capacity"):
            bulkhead.execute(reentrant)

    def test_counter_resets_after_failure(self):
        bulkhead = BulkheadPattern("bh", max_concurrent=1)

        def boom():
            raise ValueError("x")

        with pytest.raises(ValueError):
            bulkhead.execute(boom)

        assert bulkhead.get_status()["current"] == 0
        assert bulkhead.execute(lambda: "ok") == "ok"


class TestTimeoutHandler:
    def test_fast_function_returns(self):
        assert TimeoutHandler.execute_with_timeout(lambda: "fast", 5) == "fast"

    def test_slow_function_times_out(self):
        def slow():
            time.sleep(0.5)

        with pytest.raises(TimeoutError):
            TimeoutHandler.execute_with_timeout(slow, 0.05)

    def test_arguments_are_forwarded(self):
        assert TimeoutHandler.execute_with_timeout(lambda a, b: a * b, 5, 3, b=4) == 12


class TestResilientExecutor:
    def test_success_path(self):
        executor = ResilientExecutor("exec")
        assert executor.execute(lambda: "ok") == "ok"

    def test_failure_uses_fallback(self):
        executor = ResilientExecutor("exec")
        executor.retry_strategy = RetryStrategy(max_attempts=1, initial_delay=0.0)
        executor.fallback.set_value("fallback")

        def boom():
            raise RuntimeError("boom")

        assert executor.execute(boom) == "fallback"

    def test_status_shape(self):
        status = ResilientExecutor("exec").get_status()
        assert status["name"] == "exec"
        assert "circuit_breaker" in status
        assert "bulkhead" in status
