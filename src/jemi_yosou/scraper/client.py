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


RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({403, 429, 500, 502, 503, 504})

# 一般的な最新ブラウザ準拠のヘッダープロファイル（403時のみローテーションして再試行）
BROWSER_HEADER_PROFILES: tuple[dict[str, str], ...] = (
    {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Sec-CH-UA": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
        "Sec-CH-UA-Mobile": "?0",
        "Sec-CH-UA-Platform": '"Windows"',
    },
    {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Sec-CH-UA": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
        "Sec-CH-UA-Mobile": "?0",
        "Sec-CH-UA-Platform": '"macOS"',
    },
    {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
        ),
        "Sec-CH-UA": '"Microsoft Edge";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
        "Sec-CH-UA-Mobile": "?0",
        "Sec-CH-UA-Platform": '"Windows"',
    },
)


def _parse_retry_after_seconds(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    val = header_val.strip()
    try:
        secs = float(val)
        return max(secs, 0.0)
    except ValueError:
        return None


def _build_base_browser_headers(user_agent: str, profile_index: int = 0) -> dict[str, str]:
    """最新ブラウザ準拠の標準HTTPヘッダーを構築する。"""
    profile = BROWSER_HEADER_PROFILES[profile_index % len(BROWSER_HEADER_PROFILES)]
    ua = user_agent if (profile_index == 0 and user_agent) else profile["User-Agent"]
    return {
        "User-Agent": ua,
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "image/avif,image/webp,image/apng,*/*;q=0.8"
        ),
        "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
        "Referer": "https://race.netkeiba.com/top/",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "same-origin",
        "Sec-Fetch-User": "?1",
        "Sec-CH-UA": profile["Sec-CH-UA"],
        "Sec-CH-UA-Mobile": profile["Sec-CH-UA-Mobile"],
        "Sec-CH-UA-Platform": profile["Sec-CH-UA-Platform"],
        "Connection": "keep-alive",
    }


def _build_request_headers_for_url(url: str) -> dict[str, str]:
    """APIエンドポイント／サブHTML等に応じて適切な Referer・Accept ヘッダーを補完する。"""
    if "/api/" in url:
        return {
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "X-Requested-With": "XMLHttpRequest",
            "Referer": "https://race.netkeiba.com/race/shutuba.html",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
        }
    if "race_list_sub.html" in url:
        return {
            "Accept": "text/html, */*; q=0.01",
            "X-Requested-With": "XMLHttpRequest",
            "Referer": "https://race.netkeiba.com/top/race_list.html",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
        }
    return {"Referer": "https://race.netkeiba.com/top/"}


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
        self._owns_session = session is None
        self.session = session or requests.Session()
        self._profile_idx = 0
        self.session.headers.update(_build_base_browser_headers(config.user_agent, self._profile_idx))
        self._last_request_monotonic: Optional[float] = None
        self.stats = FetchStats()

    def _rotate_session_on_403(self) -> None:
        """403 Forbidden 発生時にヘッダープロファイルを切替え、自前セッションならCookieをリフレッシュする。"""
        self._profile_idx = (self._profile_idx + 1) % len(BROWSER_HEADER_PROFILES)
        if self._owns_session:
            try:
                self.session.close()
            except Exception:
                pass
            self.session = requests.Session()
        self.session.headers.update(_build_base_browser_headers(self.config.user_agent, self._profile_idx))

    def _sleep_respectfully(self) -> None:
        """前回ネットワークアクセスからの経過時間を考慮し、必ず規定間隔＋ランダムジッター以上待機する。"""
        target_interval = random.uniform(
            self.config.min_sleep_sec,
            max(self.config.min_sleep_sec, self.config.max_sleep_sec),
        )
        if self._last_request_monotonic is not None:
            elapsed = time.monotonic() - self._last_request_monotonic
            remaining = target_interval - elapsed
            if remaining > 0:
                time.sleep(remaining)

    def _compute_backoff_wait(self, attempt: int, status_code: Optional[int], retry_after: Optional[str]) -> float:
        base_wait = self.config.backoff_base_sec * (2 ** (attempt - 1))
        jitter = random.uniform(0.3, max(0.8, self.config.backoff_base_sec * 0.6))
        wait = base_wait + jitter
        if status_code == 429:
            wait = max(wait, self.config.cooldown_429_sec)
        elif status_code == 403:
            wait = max(wait, getattr(self.config, "cooldown_403_sec", 8.0) * attempt + jitter)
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
                req_headers = _build_request_headers_for_url(url)
                try:
                    resp = self.session.get(url, timeout=self.config.timeout_sec, headers=req_headers)
                except TypeError:
                    # headers 引数を受け取らないテスト用簡易モックとの後方互換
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
                    if resp.status_code == 403:
                        self._rotate_session_on_403()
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
