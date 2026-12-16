"""サーバー負荷配慮付き netkeiba HTTP クライアント。

- すべてのリクエストで SQLite gzip キャッシュを優先参照し、再取得を防止する。
- ネットワーク取得時は必ず min_sleep_sec〜max_sleep_sec（最低0.5秒以上）の
  ランダムジッター付き待機を挟む。
- 429 / 503 / 一時的ネットワーク障害時は指数バックオフ＋クールダウンで安全にリトライする。
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from typing import Optional

import requests

from jemi_yosou.config import ScraperConfig
from jemi_yosou.scraper.cache_store import CachedResponse, HttpCacheStore

logger = logging.getLogger(__name__)


@dataclass
class FetchStats:
    cache_hits: int = 0
    network_requests: int = 0
    retries: int = 0


RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def _parse_retry_after_seconds(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    val = header_val.strip()
    try:
        secs = float(val)
        return max(secs, 0.0)
    except ValueError:
        return None


class NetkeibaClient:
    """netkeiba（race.netkeiba.com）専用のレート制御＆永続キャッシュHTTPクライアント。"""

    def __init__(
        self,
        cache_store: HttpCacheStore,
        config: ScraperConfig,
        session: Optional[requests.Session] = None,
    ) -> None:
        if config.min_sleep_sec < 0.5:
            raise ValueError("サーバー負荷配慮のため min_sleep_sec は 0.5 秒以上にしてください。")
        self.cache_store = cache_store
        self.config = config
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": config.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
                "Referer": "https://race.netkeiba.com/",
            }
        )
        self._last_request_monotonic: Optional[float] = None
        self.stats = FetchStats()

    def _sleep_respectfully(self) -> None:
        """前回ネットワークアクセスからの経過時間を考慮し、必ず規定間隔以上待機する。"""
        target_interval = random.uniform(
            self.config.min_sleep_sec,
            max(self.config.min_sleep_sec, self.config.max_sleep_sec),
        )
        if self._last_request_monotonic is not None:
            elapsed = time.monotonic() - self._last_request_monotonic
            remaining = target_interval - elapsed
            if remaining > 0:
                time.sleep(remaining)
        else:
            # 初回は即実行しつつ時刻を記録
            pass

    def _compute_backoff_wait(self, attempt: int, status_code: Optional[int], retry_after: Optional[str]) -> float:
        base_wait = self.config.backoff_base_sec * (2 ** (attempt - 1))
        jitter = random.uniform(0.0, max(0.5, self.config.backoff_base_sec * 0.5))
        wait = base_wait + jitter
        if status_code == 429:
            wait = max(wait, self.config.cooldown_429_sec)
        ra_sec = _parse_retry_after_seconds(retry_after)
        if ra_sec is not None:
            wait = max(wait, ra_sec)
        return float(min(wait, 180.0))

    def get(
        self,
        url: str,
        cache_type: str,
        ttl_seconds: Optional[int] = None,
        force_refresh: bool = False,
    ) -> CachedResponse:
        """URLを取得する。キャッシュ有効時はHTTPリクエストを発行しない。"""
        if not force_refresh:
            cached = self.cache_store.get(url, ttl_seconds=ttl_seconds)
            if cached is not None:
                self.stats.cache_hits += 1
                return cached

        last_exc: Optional[Exception] = None
        for attempt in range(1, self.config.max_retries + 1):
            self._sleep_respectfully()
            try:
                self._last_request_monotonic = time.monotonic()
                self.stats.network_requests += 1
                resp = self.session.get(url, timeout=self.config.timeout_sec)

                if resp.status_code == 200:
                    return self.cache_store.put(
                        url=url,
                        cache_type=cache_type,
                        status_code=resp.status_code,
                        body_bytes=resp.content,
                        content_type=resp.headers.get("Content-Type"),
                        encoding=resp.encoding,
                    )

                if resp.status_code in RETRYABLE_STATUS_CODES:
                    self.stats.retries += 1
                    last_exc = requests.HTTPError(f"HTTP {resp.status_code} for {url}", response=resp)
                    if attempt >= self.config.max_retries:
                        break
                    wait = self._compute_backoff_wait(
                        attempt=attempt,
                        status_code=resp.status_code,
                        retry_after=resp.headers.get("Retry-After"),
                    )
                    logger.warning(
                        "netkeiba HTTP %s (%s). %.1f秒クールダウン後にリトライ (%d/%d)",
                        resp.status_code,
                        url,
                        wait,
                        attempt,
                        self.config.max_retries,
                    )
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
            except requests.RequestException as exc:
                last_exc = exc
                self.stats.retries += 1
                if attempt >= self.config.max_retries:
                    break
                wait = self._compute_backoff_wait(attempt=attempt, status_code=None, retry_after=None)
                logger.warning(
                    "HTTP通信エラー (%s): %s -> %.1f秒後リトライ (%d/%d)",
                    url,
                    exc,
                    wait,
                    attempt,
                    self.config.max_retries,
                )
                time.sleep(wait)

        raise RuntimeError(f"netkeibaからの取得に失敗しました: {url}") from last_exc
