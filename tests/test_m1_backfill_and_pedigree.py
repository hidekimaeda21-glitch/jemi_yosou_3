"""M-1 データ基盤拡充（マイグレーション・ラップ抽出・血統パーサー・低速プロファイル・レジューム・CLI）の単体テスト。"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from jemi_yosou.cli import app
from jemi_yosou.config import ScraperConfig, Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.scraper.cache_store import HttpCacheStore
from jemi_yosou.scraper.client import (
    CircuitBreakerOpenError,
    NetkeibaClient,
    _build_request_headers_for_url,
)
from jemi_yosou.scraper.collector import CollectSummary, NetkeibaCollector
from jemi_yosou.scraper.horse_parser import parse_horse_profile
from jemi_yosou.scraper.result_parser import parse_race_result


def _make_resp(status_code: int, html: str, url: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = html.encode("utf-8")
    resp.encoding = "utf-8"
    resp.headers = {"Content-Type": "text/html; charset=UTF-8"}
    resp.url = url
    return resp


def _sample_result_html(
    race_data01: str,
    dists: list[str],
    cum_times: list[str],
    sec_laps: list[str],
    pace_text: str = "ペース: M",
    include_haron: bool = True,
) -> str:
    haron_html = ""
    if include_haron:
        ths = "".join(f"<th>{d}</th>" for d in dists)
        cums = "".join(f"<td>{c}</td>" for c in cum_times)
        secs = "".join(f"<td>{s}</td>" for s in sec_laps)
        haron_html = (
            f'<div class="RapPace_Title">{pace_text}</div>'
            f'<table class="Race_HaronTime"><tr>{ths}</tr><tr>{cums}</tr><tr>{secs}</tr></table>'
        )
    return f"""
    <html><head><title>2026年12月19日 テストS</title></head><body>
      <div class="RaceName">テストS</div>
      <div class="RaceData01">{race_data01}</div>
      <div class="RaceData02"><span>3歳以上</span><span>1勝</span></div>
      <table id="All_Result_Table"><tbody>
        <tr>
          <td>1</td><td>1</td><td>1</td>
          <td><a href="/horse/2022100001">テストホース</a></td>
          <td>牡4</td><td>58.0</td>
          <td><a href="/jockey/00666">武豊</a></td>
          <td>1:34.3</td><td></td><td>1</td><td>2.1</td><td>34.5</td>
          <td>3-3</td><td><a href="/trainer/01001">栗東テスト</a></td><td>480(+2)</td>
        </tr>
      </tbody></table>
      {haron_html}
    </body></html>
    """


SAMPLE_HORSE_HTML = """
<html><body>
  <div class="horse_title">
    <h1>サンプルキング</h1>
    <p class="txt_01">現役　牡4歳　鹿毛</p>
  </div>
  <table class="db_prof_table">
    <tr><th>生年月日</th><td>2022年3月14日</td></tr>
    <tr><th>調教師</th><td>テスト厩舎</td></tr>
  </table>
  <table class="blood_table">
    <tr>
      <td rowspan="2" class="b_ml"><a href="/horse/sire/2013106101/">キタサンブラック</a><br>2012 鹿毛</td>
      <td class="b_ml"><a href="/horse/sire/2001103038/">ブラックタイド</a></td>
    </tr>
    <tr>
      <td class="b_fml"><a href="/horse/2005104287/">シュガーハート</a></td>
    </tr>
    <tr>
      <td rowspan="2" class="b_fml"><a href="/horse/000a011234/">ロードカナロア産駒母</a><br>2014 鹿毛</td>
      <td class="b_ml"><a href="/horse/sire/2008103552/">ロードカナロア</a></td>
    </tr>
    <tr>
      <td class="b_fml"><a href="/horse/2000101234/">母母テスト</a></td>
    </tr>
  </table>
</body></html>
"""


def test_legacy_db_idempotent_migration_and_lap_protection(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE races (
                race_id TEXT PRIMARY KEY,
                race_date TEXT NOT NULL,
                venue_code TEXT NOT NULL,
                venue_name TEXT NOT NULL,
                race_num INTEGER NOT NULL,
                race_name TEXT NOT NULL,
                surface TEXT NOT NULL,
                distance INTEGER,
                direction TEXT,
                weather TEXT,
                track_condition TEXT,
                grade_class TEXT,
                class_level REAL,
                field_size INTEGER,
                is_win5_leg INTEGER NOT NULL DEFAULT 0,
                is_finished INTEGER NOT NULL DEFAULT 0,
                source_url TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE horses (
                horse_id TEXT PRIMARY KEY,
                horse_name TEXT NOT NULL,
                sex TEXT,
                birth_year INTEGER,
                sire TEXT,
                dam TEXT,
                damsire TEXT,
                updated_at TEXT NOT NULL
            );
            INSERT INTO races (
                race_id, race_date, venue_code, venue_name, race_num, race_name, surface, is_finished, updated_at
            )
            VALUES ('202606050509', '2026-12-19', '06', '中山', 9, '旧S', 'turf', 1, '2026-12-19T00:00:00+00:00');
            INSERT INTO horses (horse_id, horse_name, updated_at)
            VALUES ('2022100001', '既存馬名', '2026-12-19T00:00:00+00:00');
            """
        )
        conn.commit()
    finally:
        conn.close()

    # 2回初期化しても冪等に成功すること
    repo = DatabaseRepository(db_path)
    repo.initialize()

    with repo.connect() as c:
        race_cols = {r["name"] for r in c.execute("PRAGMA table_info(races);").fetchall()}
        horse_cols = {r["name"] for r in c.execute("PRAGMA table_info(horses);").fetchall()}
        tables = {r["name"] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()}

    assert {"first_3f_sec", "last_3f_sec", "pace_diff_sec", "pace_label"} <= race_cols
    assert "pedigree_fetched_at" in horse_cols
    assert "backfill_checkpoints" in tables

    # ラップ値を保存した後に NULL 付きで再 upsert しても既存値が消えないこと
    repo.upsert_race(
        {
            "race_id": "202606050509",
            "race_date": "2026-12-19",
            "surface": "turf",
            "is_finished": 1,
            "first_3f_sec": 35.3,
            "last_3f_sec": 35.1,
            "pace_diff_sec": 0.2,
            "pace_label": "M",
        }
    )
    repo.upsert_race(
        {
            "race_id": "202606050509",
            "race_date": "2026-12-19",
            "surface": "turf",
            "is_finished": 1,
            "first_3f_sec": None,
            "last_3f_sec": None,
            "pace_diff_sec": None,
            "pace_label": None,
        }
    )
    with repo.connect() as c:
        row = c.execute(
            "SELECT first_3f_sec, last_3f_sec, pace_diff_sec, pace_label FROM races WHERE race_id='202606050509';"
        ).fetchone()
    assert row["first_3f_sec"] == pytest.approx(35.3)
    assert row["last_3f_sec"] == pytest.approx(35.1)
    assert row["pace_diff_sec"] == pytest.approx(0.2)
    assert row["pace_label"] == "M"

    # 空文字馬名で既存馬名が上書きされないこと
    repo.upsert_horse_pedigree(
        horse_id="2022100001",
        sire="キタサンブラック",
        dam="テスト母",
        damsire="ロードカナロア",
        birth_year=2022,
        horse_name="",
        mark_fetched=True,
    )
    with repo.connect() as c:
        hrow = c.execute(
            "SELECT horse_name, sire, damsire, birth_year, pedigree_fetched_at FROM horses WHERE horse_id='2022100001';"
        ).fetchone()
    assert hrow["horse_name"] == "既存馬名"
    assert hrow["sire"] == "キタサンブラック"
    assert hrow["damsire"] == "ロードカナロア"
    assert hrow["birth_year"] == 2022
    assert hrow["pedigree_fetched_at"] is not None


def test_parse_race_result_lap_and_pace_variants() -> None:
    # 1. 偶数200m距離（1600m）
    html_1600 = _sample_result_html(
        race_data01="14:31発走 / 芝1600m 右 外 / 良",
        dists=["200m", "400m", "600m", "800m", "1000m", "1200m", "1400m", "1600m"],
        cum_times=["12.7", "24.0", "35.3", "47.3", "59.2", "1:10.8", "1:22.3", "1:34.3"],
        sec_laps=["12.7", "11.3", "11.3", "12.0", "11.9", "11.6", "11.5", "12.0"],
        pace_text="ペース: M",
    )
    r1 = parse_race_result(html_1600, "202606050509")["race"]
    assert r1["first_3f_sec"] == pytest.approx(35.3)
    assert r1["last_3f_sec"] == pytest.approx(35.1)
    assert r1["pace_diff_sec"] == pytest.approx(0.2)
    assert r1["pace_label"] == "M"

    # 2. 奇数100m距離（2500m：500m/700m・1700m/1900mの線形補間）
    html_2500 = _sample_result_html(
        race_data01="16:25発走 / 芝2500m 右 / 稍",
        dists=[
            "100m", "300m", "500m", "700m", "900m", "1100m", "1300m",
            "1500m", "1700m", "1900m", "2100m", "2300m", "2500m",
        ],
        cum_times=[
            "7.0", "19.2", "31.8", "44.7", "57.6", "1:10.9", "1:23.9",
            "1:36.1", "1:48.2", "2:00.0", "2:12.7", "2:24.8", "2:36.9",
        ],
        sec_laps=[
            "7.0", "12.2", "12.6", "12.9", "12.9", "13.3", "13.0",
            "12.2", "12.1", "11.9", "12.6", "12.1", "12.1",
        ],
        pace_text="ペース: S",
    )
    r2 = parse_race_result(html_2500, "202606050712")["race"]
    # 600m = (31.8 + 44.7)/2 = 38.25, 1900m = 120.0, 2500m = 156.9 -> last_3f = 36.9
    assert r2["first_3f_sec"] == pytest.approx(38.25)
    assert r2["last_3f_sec"] == pytest.approx(36.9)
    assert r2["pace_diff_sec"] == pytest.approx(1.35)
    assert r2["pace_label"] == "S"

    # 3. 短距離1200m Hペース（前傾＝負の pace_diff_sec）
    html_1200 = _sample_result_html(
        race_data01="16:20発走 / ダ1200m 右 / 稍",
        dists=["200m", "400m", "600m", "800m", "1000m", "1200m"],
        cum_times=["11.9", "22.2", "33.2", "45.3", "57.7", "1:10.4"],
        sec_laps=["11.9", "10.3", "11.0", "12.1", "12.4", "12.7"],
        pace_text="ペース: H",
    )
    r3 = parse_race_result(html_1200, "202606050512")["race"]
    assert r3["first_3f_sec"] == pytest.approx(33.2)
    assert r3["last_3f_sec"] == pytest.approx(37.2)
    assert r3["pace_diff_sec"] == pytest.approx(-4.0)
    assert r3["pace_label"] == "H"

    # 4. 障害レース（ハロン表なし -> 4項目すべて None）
    html_obs = _sample_result_html(
        race_data01="15:01発走 / 障4100m 芝 / 稍",
        dists=[],
        cum_times=[],
        sec_laps=[],
        include_haron=False,
    )
    r4 = parse_race_result(html_obs, "202606050710")["race"]
    assert r4["first_3f_sec"] is None
    assert r4["last_3f_sec"] is None
    assert r4["pace_diff_sec"] is None
    assert r4["pace_label"] is None


def test_parse_horse_profile_and_broken_html_guard() -> None:
    parsed = parse_horse_profile(SAMPLE_HORSE_HTML, horse_id="2022104733")
    assert parsed["has_blood_table"] is True
    assert parsed["horse_name"] == "サンプルキング"
    assert parsed["sex"] == "牡"
    assert parsed["birth_year"] == 2022
    assert parsed["sire"] == "キタサンブラック"
    assert parsed["dam"] == "ロードカナロア産駒母"
    assert parsed["damsire"] == "ロードカナロア"

    broken = parse_horse_profile("<html><body>メンテナンス中です</body></html>", horse_id="2022109999")
    assert broken["has_blood_table"] is False
    assert broken["sire"] is None


def test_pedigree_tier1_priority_and_batch_idempotency(tmp_path: Path) -> None:
    repo = DatabaseRepository(tmp_path / "ped.db")
    # 1R〜8Rのみの馬（tier2）と 9R〜12R出走馬（tier1）、unknown馬を投入
    for rid, rnum, rdate in [
        ("202606050502", 2, "2026-12-19"),
        ("202606050511", 11, "2026-12-19"),
        ("202606050610", 10, "2026-12-20"),
    ]:
        repo.upsert_race(
            {
                "race_id": rid,
                "race_date": rdate,
                "venue_code": "06",
                "venue_name": "中山",
                "race_num": rnum,
                "race_name": "R",
                "surface": "turf",
                "is_finished": 1,
            }
        )
    repo.upsert_entries(
        "202606050502",
        [
            {"horse_num": 1, "frame_num": 1, "horse_id": "2022100002", "horse_name": "下級のみ馬"},
            {"horse_num": 2, "frame_num": 2, "horse_id": "unknown_202606050502_2", "horse_name": "不明馬"},
        ],
    )
    repo.upsert_entries(
        "202606050511",
        [{"horse_num": 1, "frame_num": 1, "horse_id": "2022100011", "horse_name": "メイン馬A"}],
    )
    repo.upsert_entries(
        "202606050610",
        [
            {"horse_num": 1, "frame_num": 1, "horse_id": "2022100010", "horse_name": "最新メイン馬B"},
            {"horse_num": 2, "frame_num": 2, "horse_id": "2022100011", "horse_name": "メイン馬A"},
        ],
    )

    assert repo.list_horses_missing_pedigree(tier="tier1") == ["2022100011", "2022100010"]
    assert repo.list_horses_missing_pedigree(tier="tier2") == ["2022100002"]
    assert repo.list_horses_missing_pedigree(tier="all") == ["2022100011", "2022100010", "2022100002"]

    with pytest.raises(ValueError):
        repo.list_horses_missing_pedigree(tier="invalid")

    mock_session = MagicMock()
    mock_session.get.side_effect = [
        _make_resp(200, SAMPLE_HORSE_HTML),
        _make_resp(200, "<html><body>メンテ中</body></html>"),
    ]
    cache = HttpCacheStore(repo)
    client = NetkeibaClient(
        cache, ScraperConfig().with_profile("pedigree"), session=mock_session, sleep_fn=lambda _: None
    )
    collector = NetkeibaCollector(Settings(), repo=repo, client=client)

    s1 = collector.collect_pedigrees_batch(tier="tier1", limit=10)
    assert s1.targeted_horses == 2
    assert s1.updated_horses == 1
    assert s1.missing_blood_table == 1
    assert s1.status == "PARTIAL"
    assert repo.get_pedigree_coverage()["tier1_fetched"] == 1
    assert repo.get_pedigree_coverage()["tier1_remaining"] == 1

    # 取得済み馬（2022100011）は再実行対象から外れ、壊れたHTMLで未刻印の 2022100010 のみ再取得候補に残る
    assert repo.list_horses_missing_pedigree(tier="tier1") == ["2022100010"]
    repo.upsert_horse_pedigree("2022100010", "父B", "母B", "母父B", mark_fetched=True)

    # 全件取得済みなら2回目は0リクエストで完了すること
    mock_session.get.reset_mock()
    s2 = collector.collect_pedigrees_batch(tier="tier1", limit=10)
    assert s2.targeted_horses == 0
    assert s2.status == "DONE"
    assert mock_session.get.call_count == 0


def test_scraper_profiles_batch_pause_and_circuit_breaker(tmp_path: Path) -> None:
    base = ScraperConfig(min_sleep_sec=0.8, max_sleep_sec=1.6)
    bf = base.with_profile("backfill")
    assert bf.min_sleep_sec >= 2.0 and bf.max_sleep_sec >= 3.8
    assert bf.batch_pause_every == 100 and bf.consecutive_403_limit == 3

    ped = base.with_profile("pedigree")
    assert ped.min_sleep_sec >= 2.2 and ped.max_sleep_sec >= 4.0
    assert ped.batch_pause_every == 80 and ped.consecutive_403_limit == 3

    with pytest.raises(ValueError):
        base.with_profile("unknown_profile")

    assert _build_request_headers_for_url("https://db.netkeiba.com/horse/2022100001/")["Referer"] == "https://db.netkeiba.com/"

    # バッチ休止テスト（キャッシュヒットは非計上）
    repo = DatabaseRepository(tmp_path / "client.db")
    cache = HttpCacheStore(repo)
    sleeps: list[float] = []
    mock_session = MagicMock()
    mock_session.get.return_value = _make_resp(200, "<html>ok</html>")
    cfg = ScraperConfig(
        min_sleep_sec=0.5,
        max_sleep_sec=0.5,
        batch_pause_every=2,
        batch_pause_min_sec=10.0,
        batch_pause_max_sec=10.0,
        consecutive_403_limit=3,
    )
    client = NetkeibaClient(cache, cfg, session=mock_session, sleep_fn=sleeps.append)
    client.get("https://db.netkeiba.com/horse/1/", cache_type="horse_pedigree")
    client.get("https://db.netkeiba.com/horse/1/", cache_type="horse_pedigree")  # cache hit
    client.get("https://db.netkeiba.com/horse/2/", cache_type="horse_pedigree")
    assert client.stats.batch_pauses == 0
    client.get("https://db.netkeiba.com/horse/3/", cache_type="horse_pedigree")
    assert client.stats.batch_pauses == 1
    assert any(s == pytest.approx(10.0) for s in sleeps)

    # 連続403サーキットブレーカー（200を挟めばリセット）
    cb_session = MagicMock()
    cb_session.get.side_effect = [
        _make_resp(403, "forbidden"),
        _make_resp(403, "forbidden"),
        _make_resp(200, "<html>recovered</html>"),
        _make_resp(403, "forbidden"),
        _make_resp(403, "forbidden"),
        _make_resp(403, "forbidden"),
    ]
    cb_client = NetkeibaClient(cache, cfg, session=cb_session, sleep_fn=lambda _: None)
    r_ok = cb_client.get("https://db.netkeiba.com/horse/100/", cache_type="horse_pedigree")
    assert r_ok.status_code == 200
    assert cb_client.stats.consecutive_403_trips == 0

    with pytest.raises(CircuitBreakerOpenError) as exc_info:
        cb_client.get("https://db.netkeiba.com/horse/101/", cache_type="horse_pedigree")
    assert exc_info.value.EXIT_CODE == 75
    assert cb_client.stats.consecutive_403_trips == 1


def test_backfill_month_pause_resume_and_skip_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = DatabaseRepository(tmp_path / "bf.db")
    collector = NetkeibaCollector(Settings(), repo=repo, profile="backfill")

    dates = ["2026-11-01", "2026-11-02", "2026-11-08"]
    monkeypatch.setattr(collector, "discover_kaisai_dates_in_range", lambda start_date, end_date: dates)

    called_dates: list[str] = []

    def fake_collect_date(race_date: str, **kwargs: object) -> CollectSummary:
        called_dates.append(race_date)
        if race_date == "2026-11-02" and len(called_dates) == 2:
            raise CircuitBreakerOpenError("HTTP 403 x3")
        return CollectSummary(
            dates_processed=1, expected_races=12, races_saved=12, entries_saved=160, payouts_saved=140
        )

    monkeypatch.setattr(collector, "collect_date", fake_collect_date)

    # 1回目: 11-01 完了 → 11-02 で 403 停止 → PAUSED_403 保存
    s1 = collector.backfill_month(2026, 11, min_race_num=1, max_race_num=12)
    assert s1.status == "PAUSED_403"
    assert s1.circuit_breaker_tripped is True
    assert s1.dates_processed == 1
    cp1 = repo.get_checkpoint("month:2026-11:1-12")
    assert cp1 is not None and cp1["status"] == "PAUSED_403" and cp1["last_cursor"] == "2026-11-01"

    # 2回目: resume=True で 11-01 をスキップし 11-02・11-08 から再開 → DONE
    s2 = collector.backfill_month(2026, 11, min_race_num=1, max_race_num=12, resume=True)
    assert s2.status == "DONE"
    assert s2.dates_skipped_resume == 1
    assert s2.dates_processed == 2
    assert called_dates == ["2026-11-01", "2026-11-02", "2026-11-02", "2026-11-08"]

    # 3回目: DONE チェックポイントにより SKIPPED_DONE（通信ゼロ）
    s3 = collector.backfill_month(2026, 11, min_race_num=1, max_race_num=12, resume=True)
    assert s3.status == "SKIPPED_DONE"
    assert len(called_dates) == 4


def test_cli_m1_commands_and_exit_code_75(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "cli_m1.db"
    settings = Settings(project_root=tmp_path)
    settings.paths.db_path = str(db_path)

    monkeypatch.setattr("jemi_yosou.cli.load_settings", lambda: settings)
    runner = CliRunner()

    # backfill-status
    r_status = runner.invoke(app, ["backfill-status"])
    assert r_status.exit_code == 0
    assert "M-1" in r_status.output
    assert "Tier 1" in r_status.output

    # backfill-month でサーキットブレーカー作動時に exit code 75
    class FakeTrippedCollector:
        def __init__(self, settings: Settings, profile: str = "default") -> None:
            self.repo = DatabaseRepository(settings.db_file)

        def backfill_month(self, **kwargs: object) -> object:
            from jemi_yosou.scraper.collector import BackfillMonthSummary

            return BackfillMonthSummary(
                task_key="month:2026-11:1-12",
                year=2026,
                month=11,
                status="PAUSED_403",
                scope_start="2026-11-01",
                scope_end="2026-11-30",
                circuit_breaker_tripped=True,
                error_message="HTTP 403 x3",
            )

        def collect_pedigrees_batch(self, **kwargs: object) -> object:
            from jemi_yosou.scraper.collector import PedigreeCollectSummary

            return PedigreeCollectSummary(
                task_key="pedigree:tier1",
                tier="tier1",
                status="PAUSED_403",
                circuit_breaker_tripped=True,
                error_message="HTTP 403 x3",
            )

    monkeypatch.setattr("jemi_yosou.cli.NetkeibaCollector", FakeTrippedCollector)

    r_bf = runner.invoke(app, ["backfill-month", "--month", "2026-11"])
    assert r_bf.exit_code == 75
    assert "PAUSED_403" in r_bf.output

    r_ped = runner.invoke(app, ["collect-pedigree", "--tier", "tier1", "--limit", "10"])
    assert r_ped.exit_code == 75
    assert "PAUSED_403" in r_ped.output


def _build_5gen_ped_html_with_noise(
    horse_name: str,
    sex_age: str,
    sire: str,
    dam: str,
    sire_sire: str,
    sire_dam: str,
    dam_sire: str,
    dam_dam: str,
) -> str:
    """実際の db.netkeiba.com/horse/ped/{horse_id}/（32行・rowspan=16/8/4/2・[血統][産駒]付き）を再現する。"""
    rows: list[str] = []
    for r in range(32):
        tds: list[str] = []
        if r == 0:
            tds.append(
                f'<td rowspan="16" class="b_ml">'
                f'<a href="/horse/ped/2013106101/">[血統]</a>'
                f'<a href="/horse/2013106101/">{sire}<br>Kitasan Black</a>'
                f'<br>2012 鹿毛 <a href="/horse/sire/2013106101/">[産駒]</a></td>'
            )
        elif r == 16:
            tds.append(
                f'<td rowspan="16" class="b_fml">'
                f'<a href="/horse/ped/000a011234/">[血統]</a>'
                f'<a href="/horse/000a011234/">{dam}<br>Camporese ～ Ⅰ</a>'
                f'<br>2014 青鹿毛</td>'
            )
        if r == 0:
            tds.append(f'<td rowspan="8" class="b_ml"><a href="/horse/2001103038/">{sire_sire}</a></td>')
        elif r == 8:
            tds.append(f'<td rowspan="8" class="b_fml"><a href="/horse/2005104287/">{sire_dam}</a></td>')
        elif r == 16:
            tds.append(
                f'<td rowspan="8" class="b_ml">'
                f'<a href="/horse/ped/000a011999/">[血統]</a>'
                f'<a href="/horse/sire/000a011999/">[産駒]</a>'
                f'<a href="/horse/000a011999/">{dam_sire}</a><br>2007 鹿毛</td>'
            )
        elif r == 24:
            tds.append(f'<td rowspan="8" class="b_fml"><a href="/horse/2000101234/">{dam_dam}</a></td>')
        if r % 4 == 0:
            tds.append(f'<td rowspan="4" class="b_ml"><a href="/horse/g3_{r}/">祖父3_{r}</a></td>')
        if r % 2 == 0:
            tds.append(f'<td rowspan="2" class="b_ml"><a href="/horse/g4_{r}/">祖父4_{r}</a></td>')
        tds.append(f'<td class="b_ml"><a href="/horse/g5_{r}/">祖父5_{r}</a></td>')
        rows.append(f"<tr>{''.join(tds)}</tr>")

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta http-equiv="content-type" content="text/html; charset=EUC-JP">
  <title>{horse_name} (Test Horse) | 競走馬データ - netkeiba</title>
</head>
<body>
  <div class="horse_title">
    <h1>{horse_name}</h1>
    <p class="txt_01">現役　{sex_age}　青鹿毛</p>
  </div>
  <table class="blood_table detail" summary="5代血統表">
    {''.join(rows)}
  </table>
</body>
</html>"""


def test_parse_real_5gen_pedigree_euc_jp_with_extended_chars(tmp_path: Path) -> None:
    from jemi_yosou.scraper.cache_store import CachedResponse

    html = _build_5gen_ped_html_with_noise(
        horse_name="コーチェラバレー",
        sex_age="牡4歳",
        sire="キズナ",
        dam="キャンプロック",
        sire_sire="ディープインパクト",
        sire_dam="キャットクイル",
        dam_sire="Myboycharlie Ⅰ～",
        dam_dam="Camporese",
    )
    euc_bytes = html.encode("euc_jis_2004")

    # requests が Content-Type charset 未指定時に返す ISO-8859-1 でも文字化けせず復元できること
    cached = CachedResponse(
        url="https://db.netkeiba.com/horse/ped/2022104733/",
        cache_type="horse_pedigree",
        status_code=200,
        content_type="text/html",
        encoding="ISO-8859-1",
        body_bytes=euc_bytes,
        fetched_at="2026-12-28T00:00:00+00:00",
    )
    decoded = cached.decode_text()
    parsed = parse_horse_profile(decoded, horse_id="2022104733")

    assert parsed["has_blood_table"] is True
    assert parsed["pedigree_layout"] == "5gen"
    assert parsed["horse_name"] == "コーチェラバレー"
    assert parsed["sex"] == "牡"
    assert parsed["birth_year"] == 2022  # table.db_prof_table 不在でも horse_id[:4] から補完
    assert parsed["sire"] == "キズナ"
    assert parsed["dam"] == "キャンプロック"
    assert parsed["damsire"] == "Myboycharlie Ⅰ～"


def test_collect_horse_pedigree_uses_ped_url_and_referer(tmp_path: Path) -> None:
    ped_url = "https://db.netkeiba.com/horse/ped/2022104733/"
    hdrs = _build_request_headers_for_url(ped_url)
    assert hdrs["Referer"] == "https://db.netkeiba.com/horse/2022104733/"

    html = _build_5gen_ped_html_with_noise(
        horse_name="テスト号",
        sex_age="牝3歳",
        sire="ロードカナロア",
        dam="テスト母",
        sire_sire="キングカメハメハ",
        sire_dam="レディブラッサム",
        dam_sire="ハーツクライ",
        dam_dam="祖母テスト",
    )
    repo = DatabaseRepository(tmp_path / "ped_url.db")
    cache = HttpCacheStore(repo)
    seen_urls: list[str] = []
    seen_referers: list[str] = []

    mock_session = MagicMock()

    def _fake_get(url: str, timeout: float = 20.0, headers: dict[str, str] | None = None) -> MagicMock:
        seen_urls.append(url)
        seen_referers.append((headers or {}).get("Referer", ""))
        resp = MagicMock()
        resp.status_code = 200
        resp.content = html.encode("euc_jis_2004")
        resp.encoding = "ISO-8859-1"
        resp.headers = {"Content-Type": "text/html"}
        return resp

    mock_session.get.side_effect = _fake_get
    client = NetkeibaClient(
        cache, ScraperConfig().with_profile("pedigree"), session=mock_session, sleep_fn=lambda _: None
    )
    collector = NetkeibaCollector(Settings(), repo=repo, client=client)

    info = collector.collect_horse_pedigree("2022104733")
    assert seen_urls == [ped_url]
    assert seen_referers == ["https://db.netkeiba.com/horse/2022104733/"]
    assert info["saved"] is True
    assert info["pedigree_layout"] == "5gen"
    assert info["sire"] == "ロードカナロア"
    assert info["damsire"] == "ハーツクライ"


def test_delete_checkpoint_and_cli_backfill_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "reset.db"
    settings = Settings(project_root=tmp_path)
    settings.paths.db_path = str(db_path)
    repo = DatabaseRepository(db_path)
    repo.upsert_checkpoint("pedigree:tier1", "pedigree_batch", "PARTIAL", processed_items=50, total_items=50)
    repo.upsert_checkpoint("month:2026-11:1-12", "month_backfill", "DONE", processed_items=8, total_items=8)

    monkeypatch.setattr("jemi_yosou.cli.load_settings", lambda: settings)
    runner = CliRunner()

    r_one = runner.invoke(app, ["backfill-reset", "--task-key", "pedigree:tier1"])
    assert r_one.exit_code == 0
    assert repo.get_checkpoint("pedigree:tier1") is None
    assert repo.get_checkpoint("month:2026-11:1-12") is not None

    r_all = runner.invoke(app, ["backfill-reset", "--all"])
    assert r_all.exit_code == 0
    assert repo.list_checkpoints() == []

