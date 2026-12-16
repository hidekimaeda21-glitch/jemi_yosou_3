"""SQLiteリポジトリの未来リーク遮断およびHTTPキャッシュ再取得ゼロ検証テスト。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jemi_yosou.config import ScraperConfig
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.scraper.cache_store import HttpCacheStore
from jemi_yosou.scraper.client import NetkeibaClient


def test_repository_blocks_future_leakage(tmp_path: Path) -> None:
    repo = DatabaseRepository(tmp_path / "test.db")
    for rid, rdate, pos in [
        ("202505010111", "2025-02-01", 2),
        ("202505020111", "2025-04-01", 1),
        ("202505030111", "2025-06-01", 5),
    ]:
        repo.upsert_race(
            {
                "race_id": rid,
                "race_date": rdate,
                "venue_code": "05",
                "venue_name": "東京",
                "race_num": 11,
                "race_name": "テストS",
                "surface": "turf",
                "distance": 1600,
                "is_finished": 1,
            }
        )
        repo.upsert_entries(
            rid,
            [
                {
                    "horse_num": 1,
                    "frame_num": 1,
                    "horse_id": "2022100001",
                    "horse_name": "テスト馬",
                    "finish_pos": pos,
                    "finish_status": "OK",
                }
            ],
        )

    # 2025-04-01 の予測時点では 2025-02-01 のみ参照可能（当日・未来は厳密除外）
    past = repo.get_horse_runs_strictly_before("2022100001", "2025-04-01")
    assert [r["run_date"] for r in past] == ["2025-02-01"]


def test_http_cache_prevents_second_network_call(tmp_path: Path) -> None:
    repo = DatabaseRepository(tmp_path / "cache.db")
    cache = HttpCacheStore(repo)

    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = "<html><title>有馬記念</title></html>".encode("utf-8")
    mock_resp.headers = {"Content-Type": "text/html; charset=UTF-8"}
    mock_resp.encoding = "utf-8"
    mock_session.get.return_value = mock_resp

    cfg = ScraperConfig(min_sleep_sec=0.5, max_sleep_sec=0.5)
    client = NetkeibaClient(cache, cfg, session=mock_session)

    url = "https://race.netkeiba.com/race/result.html?race_id=202506050811"
    r1 = client.get(url, cache_type="race_result", ttl_seconds=None)
    r2 = client.get(url, cache_type="race_result", ttl_seconds=None)

    assert r1.from_cache is False
    assert r2.from_cache is True
    assert "有馬記念" in r2.decode_text()
    assert mock_session.get.call_count == 1
    assert client.stats.network_requests == 1
    assert client.stats.cache_hits == 1


def test_scraper_rejects_sleep_below_half_second() -> None:
    with pytest.raises(Exception):
        ScraperConfig(min_sleep_sec=0.2, max_sleep_sec=0.3)
