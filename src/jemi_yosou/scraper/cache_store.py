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

    def decode_text(
        self, fallback_encodings: tuple[str, ...] = ("euc_jis_2004", "euc-jp", "utf-8", "cp932")
    ) -> str:
        """netkeiba（EUC-JP拡張文字 / UTF-8混在）を文字化けせず安全にデコードする。"""
        tried: list[str] = []

        def _push(enc_name: str) -> None:
            norm = enc_name.strip().lower()
            if norm and norm not in tried:
                tried.append(norm)

        # HTML先頭（meta charset / Content-Type）から宣言文字コードを優先検出
        head = self.body_bytes[:4096].decode("ascii", errors="ignore").lower()
        ct_lower = (self.content_type or "").lower()
        declares_euc = ("euc-jp" in head or "x-euc-jp" in head or "euc-jp" in ct_lower or "x-euc-jp" in ct_lower)
        declares_utf8 = ("utf-8" in head or "utf-8" in ct_lower)

        if declares_euc:
            _push("euc_jis_2004")
            _push("euc-jp")
        elif declares_utf8:
            _push("utf-8")

        # requests のヘッダ未指定時デフォルト（ISO-8859-1 / latin-1 / ascii）は日本語ページを壊すため後回しにする
        if self.encoding:
            enc_lower = self.encoding.strip().lower()
            if enc_lower in {"iso-8859-1", "latin-1", "latin1", "ascii", "us-ascii"}:
                pass
            elif enc_lower in {"euc-jp", "euc_jp", "x-euc-jp"}:
                _push("euc_jis_2004")
                _push("euc-jp")
            else:
                _push(self.encoding)

        for enc in fallback_encodings:
            _push(enc)

        for enc in tried:
            try:
                return self.body_bytes.decode(enc)
            except (UnicodeDecodeError, LookupError):
                continue

        if declares_euc:
            return self.body_bytes.decode("euc_jis_2004", errors="replace")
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
