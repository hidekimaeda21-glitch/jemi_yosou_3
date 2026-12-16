"""データ取得の混雑・枠順発表遅延に対応する断続的リトライ（ポーリング待機）制御ユーティリティ。

サーバー負荷配慮のため、リトライ間隔は十分な待機時間（デフォルト 600秒＝10分）を設け、
すでにキャッシュ取得済みのレースは再取得せず、未完了・枠順未確定のレースのみを再試行する。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Generic, Optional, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(frozen=True)
class RetryOutcome(Generic[T]):
    succeeded: bool
    attempts: int
    elapsed_seconds: float
    value: Optional[T]
    last_reason: str = ""


def run_intermittent_retry(
    attempt_fn: Callable[[int], tuple[bool, T, str]],
    max_wait_minutes: float = 75.0,
    retry_interval_seconds: float = 600.0,
    max_attempts: Optional[int] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> RetryOutcome[T]:
    """条件を満たす（is_ready=True）まで断続的にリトライを実行する。

    attempt_fn(attempt_index) -> (is_ready, payload, status_reason)
    """
    start_t = monotonic_fn()
    deadline = start_t + max(0.0, float(max_wait_minutes)) * 60.0
    interval = max(0.0, float(retry_interval_seconds))

    attempt = 0
    last_val: Optional[T] = None
    last_reason = ""

    while True:
        attempt += 1
        try:
            ready, val, reason = attempt_fn(attempt)
            last_val = val
            last_reason = reason
            if ready:
                return RetryOutcome(
                    succeeded=True,
                    attempts=attempt,
                    elapsed_seconds=max(0.0, monotonic_fn() - start_t),
                    value=val,
                    last_reason=reason,
                )
        except Exception as exc:
            last_reason = f"{type(exc).__name__}: {exc}"
            logger.warning("断続リトライ試行 %d 回目で例外発生: %s", attempt, last_reason)

        if max_attempts is not None and attempt >= max_attempts:
            break

        now_t = monotonic_fn()
        remaining = deadline - now_t
        if remaining <= 0 or interval <= 0:
            break

        wait_sec = min(interval, remaining)
        logger.warning(
            "データ未完了/混雑のため %.0f 秒待機後に再試行します (試行 %d / 理由: %s)",
            wait_sec,
            attempt,
            last_reason,
        )
        sleep_fn(wait_sec)

    return RetryOutcome(
        succeeded=False,
        attempts=attempt,
        elapsed_seconds=max(0.0, monotonic_fn() - start_t),
        value=last_val,
        last_reason=last_reason,
    )
