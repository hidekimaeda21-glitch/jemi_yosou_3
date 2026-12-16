"""SQLite DB軽量化（http_cache掃除＋VACUUM）・シードDB出力/復元・日次ウォークフォワード検証・Actions設定のテスト。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from jemi_yosou.backtest.walk_forward import run_walk_forward_backtest
from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.scraper.cache_store import HttpCacheStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _seed_sample_db(db_path: Path) -> DatabaseRepository:
    repo = DatabaseRepository(db_path)
    cache = HttpCacheStore(repo)

    # 確定レース（2025-10-01）と未確定レース（2026-12-20）を登録
    repo.upsert_race(
        {
            "race_id": "202506010111",
            "race_date": "2025-10-01",
            "venue_code": "06",
            "venue_name": "中山",
            "race_num": 11,
            "race_name": "確定テストS",
            "surface": "turf",
            "distance": 2000,
            "is_finished": 1,
        }
    )
    repo.upsert_entries(
        "202506010111",
        [
            {"horse_num": 1, "frame_num": 1, "horse_id": "h1", "horse_name": "確定馬A", "finish_pos": 1},
            {"horse_num": 2, "frame_num": 2, "horse_id": "h2", "horse_name": "確定馬B", "finish_pos": 2},
        ],
    )
    repo.upsert_race(
        {
            "race_id": "202606050611",
            "race_date": "2026-12-20",
            "venue_code": "06",
            "venue_name": "中山",
            "race_num": 11,
            "race_name": "未確定テストS",
            "surface": "turf",
            "distance": 2000,
            "is_finished": 0,
        }
    )

    # 確定済みHTML（削除対象）・未確定の新鮮HTML（保持対象）・古いカレンダーキャッシュ（keep_days超過で削除対象）
    big_payload = ("<html>" + ("x" * 20000) + "</html>").encode("utf-8")
    cache.put(
        url="https://race.netkeiba.com/race/result.html?race_id=202506010111",
        cache_type="race_result",
        status_code=200,
        body_bytes=big_payload,
    )
    cache.put(
        url="https://race.netkeiba.com/race/shutuba.html?race_id=202606050611",
        cache_type="shutuba",
        status_code=200,
        body_bytes=b"<html>upcoming</html>",
    )
    cache.put(
        url="https://race.netkeiba.com/top/calendar.html?year=2025&month=10",
        cache_type="calendar",
        status_code=200,
        body_bytes=b"<html>old calendar</html>",
    )
    old_ts = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    with repo.transaction() as conn:
        conn.execute(
            "UPDATE http_cache SET fetched_at = ? WHERE cache_type = 'calendar';",
            (old_ts,),
        )
    return repo


def test_compact_http_cache_purges_finished_and_old_while_preserving_structured_data(tmp_path: Path) -> None:
    repo = _seed_sample_db(tmp_path / "jemi.db")
    res = repo.compact_http_cache(keep_days=14, purge_finished_html=True, vacuum=True)

    # 確定済みresultと30日前のcalendarが削除され、新鮮な未確定shutubaのみ残ること
    assert res["deleted_http_cache_rows"] == 2
    assert res["remaining_http_cache_rows"] == 1
    assert res["after_bytes"] <= res["before_bytes"]

    # 構造化テーブル（races, race_entries）は1件も消えていないこと
    summary = repo.get_db_summary()
    assert summary["races"] == 2
    assert summary["race_entries"] == 2


def test_export_and_restore_seed_gzip_roundtrip_and_safety_guard(tmp_path: Path) -> None:
    src_repo = _seed_sample_db(tmp_path / "src.db")
    seed_gz = tmp_path / "jemi_yosou_seed.db.gz"

    exported = src_repo.export_seed_gzip(seed_gz, strip_http_cache=True)
    assert seed_gz.exists()
    assert exported["finished_races"] == 1
    assert exported["min_race_date"] == "2025-10-01"
    assert exported["gzip_bytes"] > 0

    # 元のDBの http_cache は壊れていないこと
    assert src_repo.get_db_summary()["http_cache"] == 3

    # 空の新規DBへ復元できること（かつ復元後の http_cache は0件で軽量）
    dst_repo = DatabaseRepository(tmp_path / "dst.db")
    restored = dst_repo.restore_seed_gzip(seed_gz, overwrite=False)
    assert restored["restored"] is True
    assert restored["finished_races"] == 1
    assert dst_repo.get_db_summary()["http_cache"] == 0
    assert dst_repo.get_db_summary()["races"] == 2

    # 既に同数以上の確定レースがある場合、overwrite=False なら上書き保護されること
    skipped = dst_repo.restore_seed_gzip(seed_gz, overwrite=False)
    assert skipped["restored"] is False

    # overwrite=True なら強制上書きできること
    forced = dst_repo.restore_seed_gzip(seed_gz, overwrite=True)
    assert forced["restored"] is True


def test_walk_forward_rejects_invalid_granularity(tmp_path: Path) -> None:
    repo = DatabaseRepository(tmp_path / "empty.db")
    settings = Settings()
    with pytest.raises(ValueError, match="granularity"):
        run_walk_forward_backtest(settings=settings, granularity="weekly", repo=repo)  # type: ignore[arg-type]


def test_workflow_includes_18m_seed_restore_backfill_and_compaction() -> None:
    wf_path = PROJECT_ROOT / ".github" / "workflows" / "weekend_predict.yml"
    raw = wf_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)

    on_block = doc.get("on") or doc.get(True)
    mode_options = on_block["workflow_dispatch"]["inputs"]["mode"]["options"]
    assert "backfill-history" in mode_options
    assert "db-compact" in mode_options
    assert "backtest_granularity" in on_block["workflow_dispatch"]["inputs"]
    assert "gh release download db-seed" in raw
    assert "jemi db-restore-seed" in raw
    assert "jemi db-compact" in raw
    assert "--skip-existing" in raw
