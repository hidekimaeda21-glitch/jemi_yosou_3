"""SQLiteベースのgzip圧縮HTTPレスポンスキャッシュ。

同じURLを二度とnetkeibaへ再リクエストしないための永続キャッシュ層。
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from jemi_yosou.db.repository import DatabaseRepository, utc_now_iso


@dataclass(frozen=True)
class CachedResponse:
    url: str
    cache_type: str
    status_code: int
    content_type: Optional[str]
    encoding: Optional[str]
    body_bytes: bytes
    fetched_at: str
    from_cache: bool = True

    def decode_text(self, fallback_encodings: tuple[str, ...] = ("euc-jp", "cp932", "utf-8")) -> str:
        """netkeiba（EUC-JP / UTF-8混在）を安全にテキストへデコードする。"""
        tried: list[str] = []
        if self.encoding:
            tried.append(self.encoding)
        # HTMLメタタグのcharsetヒントを優先検出
        head = self.body_bytes[:2048].decode("ascii", errors="ignore").lower()
        if "euc-jp" in head and "euc-jp" not in tried:
            tried.insert(0, "euc-jp")
        elif "utf-8" in head and "utf-8" not in tried:
            tried.insert(0, "utf-8")
        for enc in fallback_encodings:
            if enc not in tried:
                tried.append(enc)

        for enc in tried:
            try:
                return self.body_bytes.decode(enc)
            except (UnicodeDecodeError, LookupError):
                continue
        return self.body_bytes.decode("utf-8", errors="replace")


class HttpCacheStore:
    """SQLite の http_cache テーブルを使ったgzip永続キャッシュ。"""

    def __init__(self, repo: DatabaseRepository) -> None:
        self.repo = repo

    def get(
        self,
        url: str,
        ttl_seconds: Optional[int] = None,
    ) -> Optional[CachedResponse]:
        """キャッシュを検索する。ttl_seconds=None は無期限（確定データ用）。"""
        with self.repo.connect() as conn:
            row = conn.execute(
                """
                SELECT url, cache_type, status_code, content_type, encoding, body_gzip, fetched_at
                FROM http_cache
                WHERE url = ?;
                """,
                (url,),
            ).fetchone()

        if row is None:
            return None

        if ttl_seconds is not None:
            fetched_dt = datetime.fromisoformat(row["fetched_at"])
            if fetched_dt.tzinfo is None:
                fetched_dt = fetched_dt.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) - fetched_dt > timedelta(seconds=ttl_seconds):
                return None

        body_bytes = gzip.decompress(row["body_gzip"])
        return CachedResponse(
            url=row["url"],
            cache_type=row["cache_type"],
            status_code=int(row["status_code"]),
            content_type=row["content_type"],
            encoding=row["encoding"],
            body_bytes=body_bytes,
            fetched_at=row["fetched_at"],
            from_cache=True,
        )

    def put(
        self,
        url: str,
        cache_type: str,
        status_code: int,
        body_bytes: bytes,
        content_type: Optional[str] = None,
        encoding: Optional[str] = None,
    ) -> CachedResponse:
        now = utc_now_iso()
        compressed = gzip.compress(body_bytes, compresslevel=6)
        with self.repo.transaction() as conn:
            conn.execute(
                """
                INSERT INTO http_cache (
                    url, cache_type, status_code, content_type, encoding, body_gzip, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    cache_type = excluded.cache_type,
                    status_code = excluded.status_code,
                    content_type = excluded.content_type,
                    encoding = excluded.encoding,
                    body_gzip = excluded.body_gzip,
                    fetched_at = excluded.fetched_at;
                """,
                (url, cache_type, status_code, content_type, encoding, compressed, now),
            )
        return CachedResponse(
            url=url,
            cache_type=cache_type,
            status_code=status_code,
            content_type=content_type,
            encoding=encoding,
            body_bytes=body_bytes,
            fetched_at=now,
            from_cache=False,
        )

    def count(self) -> int:
        with self.repo.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM http_cache;").fetchone()[0])
