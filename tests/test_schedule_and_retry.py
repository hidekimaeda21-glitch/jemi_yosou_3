"""JRA開催日自動判定（平日・祝日・代替開催対応）と混雑・枠順遅延リトライ機能のユニットテスト。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests
import yaml

from jemi_yosou.config import ScraperConfig, Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.scraper.cache_store import CachedResponse, HttpCacheStore
from jemi_yosou.scraper.client import RETRYABLE_STATUS_CODES, NetkeibaClient, _parse_retry_after_seconds
from jemi_yosou.scraper.collector import (
    FrameNotReadyError,
    NetkeibaCollector,
    has_confirmed_frame_and_numbers,
)
from jemi_yosou.scraper.race_list_parser import RaceListItem
from jemi_yosou.scraper.retry_runner import run_intermittent_retry
from jemi_yosou.scraper.schedule_checker import JST, resolve_jra_schedule_dates

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_shutuba_html(confirmed: bool = True) -> str:
    """テスト用の netkeiba 出馬表HTMLを生成（confirmed=False なら枠番・馬番が空の状態を再現）。"""
    rows = []
    runners = [
        (1, 1, "2023100001", "テストホープ", "牡3", "57.0", "01001", "武豊", "01010", "栗東・友道"),
        (2, 2, "2023100002", "サンプルエース", "牝3", "55.0", "01002", "ルメール", "01011", "美浦・木村"),
        (3, 3, "2023100003", "リトライスター", "牡4", "58.0", "01003", "川田", "01012", "栗東・中内田"),
    ]
    for fn, hn, hid, hname, sa, wc, jid, jname, tid, tname in runners:
        fn_str = str(fn) if confirmed else ""
        hn_str = str(hn) if confirmed else ""
        rows.append(
            f"""
            <tr class="HorseList">
              <td>{fn_str}</td>
              <td>{hn_str}</td>
              <td></td>
              <td class="HorseInfo"><a href="/horse/{hid}/">{hname}</a></td>
              <td class="Barei">{sa}</td>
              <td>{wc}</td>
              <td class="Jockey"><a href="/jockey/result/recent/{jid}/">{jname}</a></td>
              <td class="Trainer"><a href="/trainer/result/recent/{tid}/">{tname}</a></td>
              <td>480(+2)</td>
              <td>3.5</td>
              <td>1</td>
            </tr>
            """
        )
    return f"""
    <html>
      <head><title>テストステークス 出馬表 | 2027年1月5日 中山11R</title></head>
      <body>
        <div class="RaceName">テストステークス</div>
        <div class="RaceData01">15:35発走 / 芝2000m (右) / 天候:晴 / 馬場:良</div>
        <div class="RaceData02"><span>1回</span><span>中山</span><span>1日目</span><span>オープン</span></div>
        <table class="Shutuba_Table">
          {"".join(rows)}
        </table>
      </body>
    </html>
    """


class TestJraScheduleChecker:
    """平日・祝日・3日間開催・年跨ぎ・代替開催を含むJRA開催日自動判定の検証。"""

    def test_friday_1200_predict_detects_saturday(self) -> None:
        cal = {(2026, 12): ["2026-12-12", "2026-12-13"]}
        now = datetime(2026, 12, 11, 12, 0, tzinfo=JST)  # 金曜12:00
        dates = resolve_jra_schedule_dates("predict", lambda y, m: cal.get((y, m), []), now_jst=now)
        assert dates == ["2026-12-12"]

    def test_saturday_1200_predict_keeps_today_and_adds_sunday(self) -> None:
        cal = {(2026, 12): ["2026-12-12", "2026-12-13"]}
        now = datetime(2026, 12, 12, 12, 0, tzinfo=JST)  # 土曜12:00
        dates = resolve_jra_schedule_dates("predict", lambda y, m: cal.get((y, m), []), now_jst=now)
        assert dates == ["2026-12-12", "2026-12-13"]

    def test_sunday_1200_predict_skips_when_monday_has_no_kaisai(self) -> None:
        cal = {(2026, 12): ["2026-12-12", "2026-12-13"]}
        now = datetime(2026, 12, 13, 12, 0, tzinfo=JST)  # 日曜12:00（月曜開催なし）
        dates = resolve_jra_schedule_dates("predict", lambda y, m: cal.get((y, m), []), now_jst=now)
        assert dates == []

    def test_three_day_holiday_weekend_detects_monday_on_sunday(self) -> None:
        cal = {(2027, 1): ["2027-01-09", "2027-01-10", "2027-01-11"]}
        now = datetime(2027, 1, 10, 12, 0, tzinfo=JST)  # 日曜12:00（成人の日・月曜開催あり）
        dates = resolve_jra_schedule_dates("predict", lambda y, m: cal.get((y, m), []), now_jst=now)
        assert dates == ["2027-01-10", "2027-01-11"]

    def test_weekday_kimpai_full_lifecycle(self) -> None:
        """平日開催（例：火曜1/5 金杯）の前日predict・当日refresh-odds・翌日collect-resultsを全自動検出。"""
        cal = {(2027, 1): ["2027-01-05", "2027-01-09", "2027-01-10"]}

        # 前日（月曜 1/4 12:00 JST）: predict 実行対象あり
        assert resolve_jra_schedule_dates(
            "predict",
            lambda y, m: cal.get((y, m), []),
            now_jst=datetime(2027, 1, 4, 12, 0, tzinfo=JST),
        ) == ["2027-01-05"]

        # 当日朝（火曜 1/5 08:30 JST）: refresh-odds 実行対象あり
        assert resolve_jra_schedule_dates(
            "refresh-odds",
            lambda y, m: cal.get((y, m), []),
            now_jst=datetime(2027, 1, 5, 8, 30, tzinfo=JST),
        ) == ["2027-01-05"]

        # 当日昼（火曜 1/5 12:00 JST）: 翌日1/6は非開催なので predict はスキップ
        assert (
            resolve_jra_schedule_dates(
                "predict",
                lambda y, m: cal.get((y, m), []),
                now_jst=datetime(2027, 1, 5, 12, 0, tzinfo=JST),
            )
            == []
        )

        # 翌日朝（水曜 1/6 07:00 JST）: 前日1/5開催の結果収集＆自動精算対象あり
        assert resolve_jra_schedule_dates(
            "collect-results",
            lambda y, m: cal.get((y, m), []),
            now_jst=datetime(2027, 1, 6, 7, 0, tzinfo=JST),
        ) == ["2027-01-05"]

        # 非開催日翌朝（木曜 1/7 07:00 JST）: 前日非開催なのでスキップ
        assert (
            resolve_jra_schedule_dates(
                "collect-results",
                lambda y, m: cal.get((y, m), []),
                now_jst=datetime(2027, 1, 7, 7, 0, tzinfo=JST),
            )
            == []
        )

    def test_cross_year_month_lookup_and_rescheduled_fallback(self) -> None:
        """年跨ぎ（12/31 -> 1/1）およびカレンダー未掲載の平日代替開催フォールバックを検証。"""
        queried_months: list[tuple[int, int]] = []

        def _fetch_cal(y: int, m: int) -> list[str]:
            queried_months.append((y, m))
            return []

        now = datetime(2026, 12, 31, 12, 0, tzinfo=JST)
        dates = resolve_jra_schedule_dates(
            "predict",
            _fetch_cal,
            now_jst=now,
            has_race_list_fn=lambda ds: ds == "2027-01-01",
        )
        assert (2026, 12) in queried_months
        assert (2027, 1) in queried_months
        assert dates == ["2027-01-01"]


class TestHttpClientRetry:
    """HTTP 429/500/502/503/504 およびタイムアウト時の指数バックオフ・リトライ検証。"""

    def test_retryable_status_codes_and_retry_after(self) -> None:
        assert {429, 500, 502, 503, 504}.issubset(RETRYABLE_STATUS_CODES)
        assert _parse_retry_after_seconds("15") == 15.0
        assert _parse_retry_after_seconds("invalid") is None

    def test_client_recovers_from_429_503_timeout_then_200(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = DatabaseRepository(tmp_path / "test.db")
        cache = HttpCacheStore(repo)
        cfg = ScraperConfig(
            min_sleep_sec=0.5,
            max_sleep_sec=0.5,
            max_retries=5,
            backoff_base_sec=1.0,
            cooldown_429_sec=10.0,
        )

        sleep_calls: list[float] = []
        monkeypatch.setattr("jemi_yosou.scraper.client.time.sleep", lambda s: sleep_calls.append(float(s)))

        resp_429 = MagicMock(status_code=429, headers={"Retry-After": "12"}, content=b"", encoding="utf-8")
        resp_503 = MagicMock(status_code=503, headers={}, content=b"", encoding="utf-8")
        resp_502 = MagicMock(status_code=502, headers={}, content=b"", encoding="utf-8")
        resp_200 = MagicMock(
            status_code=200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=b"<html>ok</html>",
            encoding="utf-8",
        )

        session = MagicMock(spec=requests.Session)
        session.headers = {}
        session.get.side_effect = [
            resp_429,
            requests.Timeout("read timed out"),
            resp_503,
            resp_502,
            resp_200,
        ]

        client = NetkeibaClient(cache_store=cache, config=cfg, session=session)
        result = client.get("https://race.netkeiba.com/test", cache_type="shutuba")

        assert result.status_code == 200
        assert result.decode_text() == "<html>ok</html>"
        assert client.stats.network_requests == 5
        assert client.stats.retries == 4
        # 429 の Retry-After=12秒 が反映されていること
        assert any(s >= 12.0 for s in sleep_calls)

    def test_client_raises_after_exhausting_retries(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        repo = DatabaseRepository(tmp_path / "test.db")
        cache = HttpCacheStore(repo)
        cfg = ScraperConfig(min_sleep_sec=0.5, max_sleep_sec=0.5, max_retries=3, backoff_base_sec=1.0)
        monkeypatch.setattr("jemi_yosou.scraper.client.time.sleep", lambda _s: None)

        session = MagicMock(spec=requests.Session)
        session.headers = {}
        session.get.return_value = MagicMock(status_code=500, headers={}, content=b"err", encoding="utf-8")

        client = NetkeibaClient(cache_store=cache, config=cfg, session=session)
        with pytest.raises(RuntimeError, match="取得に失敗"):
            client.get("https://race.netkeiba.com/fail500", cache_type="shutuba")
        assert client.stats.network_requests == 3


class TestFrameReadinessAndIntermittentRetry:
    """枠順未確定検知（FrameNotReadyError）およびパイプライン断続リトライ制御の検証。"""

    def test_has_confirmed_frame_and_numbers(self) -> None:
        assert not has_confirmed_frame_and_numbers([])
        assert not has_confirmed_frame_and_numbers([{"frame_num": 1, "horse_num": 1}])
        assert not has_confirmed_frame_and_numbers(
            [{"frame_num": None, "horse_num": 1}, {"frame_num": 2, "horse_num": 2}]
        )
        assert not has_confirmed_frame_and_numbers([{"frame_num": 1, "horse_num": 1}, {"frame_num": 2, "horse_num": 1}])
        assert has_confirmed_frame_and_numbers([{"frame_num": 1, "horse_num": 1}, {"frame_num": 2, "horse_num": 2}])

    def test_collect_upcoming_race_retries_until_frames_confirmed(self, tmp_path: Path) -> None:
        repo = DatabaseRepository(tmp_path / "test.db")
        settings = Settings()

        unconfirmed_resp = CachedResponse(
            url="https://race.netkeiba.com/race/shutuba.html?race_id=202706010111",
            cache_type="shutuba",
            status_code=200,
            content_type="text/html",
            encoding="utf-8",
            body_bytes=_make_shutuba_html(confirmed=False).encode("utf-8"),
            fetched_at="2027-01-04T12:00:00+09:00",
        )
        confirmed_resp = CachedResponse(
            url="https://race.netkeiba.com/race/shutuba.html?race_id=202706010111",
            cache_type="shutuba",
            status_code=200,
            content_type="text/html",
            encoding="utf-8",
            body_bytes=_make_shutuba_html(confirmed=True).encode("utf-8"),
            fetched_at="2027-01-04T12:00:10+09:00",
        )

        mock_client = MagicMock(spec=NetkeibaClient)
        mock_client.stats = MagicMock(cache_hits=0, network_requests=2)
        mock_client.get.side_effect = [unconfirmed_resp, confirmed_resp]

        collector = NetkeibaCollector(settings=settings, repo=repo, client=mock_client)
        slept: list[float] = []
        entries_n, _, _ = collector.collect_upcoming_race(
            race_id="202706010111",
            race_date="2027-01-05",
            include_past5=False,
            include_odds=False,
            require_confirmed_frames=True,
            frame_retry_attempts=2,
            frame_retry_wait_sec=5.0,
            sleep_fn=lambda s: slept.append(s),
        )
        assert entries_n == 3
        assert slept == [5.0]

    def test_collect_upcoming_race_raises_when_still_unconfirmed(self, tmp_path: Path) -> None:
        repo = DatabaseRepository(tmp_path / "test.db")
        settings = Settings()

        unconfirmed_resp = CachedResponse(
            url="https://race.netkeiba.com/race/shutuba.html?race_id=202706010111",
            cache_type="shutuba",
            status_code=200,
            content_type="text/html",
            encoding="utf-8",
            body_bytes=_make_shutuba_html(confirmed=False).encode("utf-8"),
            fetched_at="2027-01-04T12:00:00+09:00",
        )
        mock_client = MagicMock(spec=NetkeibaClient)
        mock_client.get.return_value = unconfirmed_resp
        collector = NetkeibaCollector(settings=settings, repo=repo, client=mock_client)

        with pytest.raises(FrameNotReadyError):
            collector.collect_upcoming_race(
                race_id="202706010111",
                race_date="2027-01-05",
                include_past5=False,
                include_odds=False,
                require_confirmed_frames=True,
                frame_retry_attempts=2,
                frame_retry_wait_sec=0.0,
                sleep_fn=lambda _s: None,
            )

    def test_collect_date_with_retry_skips_ready_races_and_completes_on_retry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """1回目でR9混雑失敗・R10枠順未確定・R11成功 → 2回目でR11を再取得せずスキップしR9/R10完了。"""
        repo = DatabaseRepository(tmp_path / "test.db")
        settings = Settings()
        collector = NetkeibaCollector(settings=settings, repo=repo)

        items = [
            RaceListItem(
                race_id=f"2027060101{rn:02d}",
                race_date="2027-01-05",
                venue_code="06",
                venue_name="中山",
                race_num=rn,
                race_name=f"テスト{rn}R",
                surface="turf",
                distance=2000,
                field_size=12,
                grade_class="OP",
                class_level=7,
                is_win5_leg=(rn >= 10),
                is_finished=False,
            )
            for rn in (9, 10, 11)
        ]
        monkeypatch.setattr(collector, "fetch_race_list_for_date", lambda *_a, **_k: items)

        call_counts: dict[str, int] = {"202706010109": 0, "202706010110": 0, "202706010111": 0}

        def _fake_upcoming(race_id: str, race_date: str, **_kwargs: Any) -> tuple[int, int, int]:
            call_counts[race_id] += 1
            if race_id == "202706010109" and call_counts[race_id] == 1:
                raise RuntimeError("503 temporary congestion")
            if race_id == "202706010110" and call_counts[race_id] == 1:
                raise FrameNotReadyError("枠順発表前")
            repo.upsert_race(
                {
                    "race_id": race_id,
                    "race_date": race_date,
                    "venue_code": "06",
                    "venue_name": "中山",
                    "race_num": int(race_id[-2:]),
                    "race_name": f"テスト{race_id[-2:]}R",
                    "surface": "turf",
                    "distance": 2000,
                    "is_finished": 0,
                }
            )
            repo.upsert_entries(
                race_id,
                [
                    {"horse_num": 1, "frame_num": 1, "horse_id": f"h{race_id}_1", "horse_name": "馬A"},
                    {"horse_num": 2, "frame_num": 2, "horse_id": f"h{race_id}_2", "horse_name": "馬B"},
                ],
            )
            return 2, 0, 0

        monkeypatch.setattr(collector, "collect_upcoming_race", _fake_upcoming)

        clock = {"t": 0.0}
        slept: list[float] = []

        def _fake_sleep(sec: float) -> None:
            slept.append(sec)
            clock["t"] += sec

        outcome = collector.collect_date_with_retry(
            race_date="2027-01-05",
            min_race_num=9,
            max_race_num=12,
            include_past5=False,
            include_odds=False,
            only_finished=False,
            max_wait_minutes=75.0,
            retry_interval_seconds=600.0,
            sleep_fn=_fake_sleep,
            monotonic_fn=lambda: clock["t"],
        )

        assert outcome.succeeded is True
        assert outcome.attempts == 2
        assert outcome.value is not None and outcome.value.is_complete
        assert slept == [600.0]
        # R11は1回目でDB保存済みのため、2回目で再取得されないこと（サーバー負荷配慮）
        assert call_counts["202706010111"] == 1
        assert call_counts["202706010109"] == 2
        assert call_counts["202706010110"] == 2

    def test_run_intermittent_retry_respects_deadline(self) -> None:
        clock = {"t": 0.0}
        waits: list[float] = []

        def _fake_sleep(sec: float) -> None:
            waits.append(sec)
            clock["t"] += sec

        outcome = run_intermittent_retry(
            attempt_fn=lambda _i: (False, None, "まだ未完了"),
            max_wait_minutes=25.0,
            retry_interval_seconds=600.0,
            sleep_fn=_fake_sleep,
            monotonic_fn=lambda: clock["t"],
        )
        assert outcome.succeeded is False
        # 0分(1回目) -> 10分待機 -> 10分(2回目) -> 10分待機 -> 20分(3回目) -> 残り5分待機 -> 25分(4回目)で終了
        assert waits == [600.0, 600.0, 300.0]
        assert outcome.attempts == 4


class TestDailyWorkflowConfig:
    """GitHub Actions 毎日JRA開催判定・前日12:00更新・断続リトライ設定の検証。"""

    def test_weekend_predict_workflow_daily_schedule_and_retry_flags(self) -> None:
        wf_path = PROJECT_ROOT / ".github" / "workflows" / "weekend_predict.yml"
        raw = wf_path.read_text(encoding="utf-8")
        doc = yaml.safe_load(raw)

        on_block = doc.get("on") or doc.get(True)
        crons = [item["cron"] for item in on_block["schedule"]]
        assert "0 3 * * *" in crons  # 毎日 12:00 JST（翌日開催の前日予測）
        assert "0 22 * * *" in crons  # 毎日 07:00 JST（前日開催の結果収集＆自動精算）
        assert "30 23 * * *" in crons  # 毎日 08:30 JST（当日開催の朝オッズ更新）
        assert "30 3 * * *" in crons  # 毎日 12:30 JST（当日開催の昼オッズ更新）
        assert "20 4 * * *" in crons  # 毎日 13:20 JST（9R・WIN5締切直前オッズ更新）
        assert "5 5 * * *" in crons  # 毎日 14:05 JST（メイン11R発走前オッズ更新）
        assert "0 12 * * *" in crons  # 毎日 21:00 JST（翌日開催の前売りオッズ反映）

        assert "--check-jra-calendar" in raw
        assert "steps.plan.outputs.should_run == 'true'" in raw
        assert "--wait-until-ready" in raw
        assert "jemi settle-performance" in raw

    def test_weekend_predict_workflow_has_non_fatal_gap_fill_guard(self) -> None:
        """履歴ギャップ補完(collect-range)の403等一時失敗でワークフロー全体が停止しないことを検証。"""
        wf_path = PROJECT_ROOT / ".github" / "workflows" / "weekend_predict.yml"
        raw = wf_path.read_text(encoding="utf-8")
        # YAML構文が正常にパース可能であること
        doc = yaml.safe_load(raw)
        assert isinstance(doc, dict)
        assert "if ! jemi collect-range --start-date \"$NEXT_GAP\"" in raw
        assert "::warning::履歴ギャップ補完" in raw


class TestForbidden403AndCalendarFallback:
    """403 Forbidden 回避リトライおよび calendar.html 非依存の代替取得ルート検証。"""

    def test_client_403_rotates_browser_profile_and_recovers_to_200(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert 403 in RETRYABLE_STATUS_CODES
        repo = DatabaseRepository(tmp_path / "test_403.db")
        cache = HttpCacheStore(repo)
        cfg = ScraperConfig(
            min_sleep_sec=0.5,
            max_sleep_sec=0.5,
            max_retries=4,
            backoff_base_sec=1.0,
            cooldown_403_sec=8.0,
        )

        sleep_calls: list[float] = []
        monkeypatch.setattr("jemi_yosou.scraper.client.time.sleep", lambda s: sleep_calls.append(float(s)))

        resp_403 = MagicMock(status_code=403, headers={}, content=b"Forbidden", encoding="utf-8")
        resp_200 = MagicMock(
            status_code=200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=b"<html>recovered</html>",
            encoding="utf-8",
        )

        session = MagicMock(spec=requests.Session)
        session.headers = {}
        seen_uas: list[str] = []

        def _fake_get(url: str, timeout: float = 20.0, headers: dict[str, str] | None = None) -> MagicMock:
            seen_uas.append(str(session.headers.get("User-Agent", "")))
            assert "Accept-Language" in session.headers
            assert "Sec-Fetch-Mode" in session.headers
            assert headers is not None and "Referer" in headers
            return resp_403 if len(seen_uas) == 1 else resp_200

        session.get.side_effect = _fake_get

        client = NetkeibaClient(cache_store=cache, config=cfg, session=session)
        result = client.get(
            "https://race.netkeiba.com/top/calendar.html?year=2026&month=12",
            cache_type="calendar",
        )
        assert result.status_code == 200
        assert result.decode_text() == "<html>recovered</html>"
        assert client.stats.network_requests == 2
        assert client.stats.retries == 1
        # 403 後に別ブラウザプロファイルへ切り替わり、クールダウン待機(>=8秒)が入ったこと
        assert len(seen_uas) == 2
        assert seen_uas[0] != seen_uas[1]
        assert any(s >= 8.0 for s in sleep_calls)

    def test_discover_kaisai_dates_short_span_bypasses_calendar_html(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """1〜3日間の短期間ギャップ補充は calendar.html を呼ばず race_list_sub.html で直接判定すること。"""
        repo = DatabaseRepository(tmp_path / "short_span.db")
        collector = NetkeibaCollector(settings=Settings(), repo=repo)

        def _forbid_calendar(_y: int, _m: int, **_kw: Any) -> list[str]:
            raise AssertionError("短期間では calendar.html を呼んではいけない")

        dummy_item = RaceListItem(
            race_id="202606050611",
            race_date="2026-12-20",
            venue_code="06",
            venue_name="中山",
            race_num=11,
            race_name="ディセンバーS",
            surface="turf",
            distance=1800,
            field_size=16,
            grade_class="OP",
            class_level=7,
            is_win5_leg=True,
            is_finished=True,
        )
        monkeypatch.setattr(collector, "fetch_kaisai_dates", _forbid_calendar)
        monkeypatch.setattr(
            collector,
            "fetch_race_list_for_date",
            lambda ds, **_kw: [dummy_item] if ds == "2026-12-20" else [],
        )

        found = collector.discover_kaisai_dates_in_range("2026-12-20", "2026-12-20")
        assert found == ["2026-12-20"]

    def test_discover_kaisai_dates_falls_back_to_race_list_sub_on_calendar_403(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """4日以上の期間で calendar.html が 403 失敗しても代替ルートで安全に開催日を取得できること。"""
        repo = DatabaseRepository(tmp_path / "fallback_403.db")
        collector = NetkeibaCollector(settings=Settings(), repo=repo)

        def _calendar_403(y: int, m: int, **_kw: Any) -> list[str]:
            raise RuntimeError(f"netkeibaからの取得に失敗しました: calendar {y}-{m} (403 Forbidden)")

        dummy_item = RaceListItem(
            race_id="202606050611",
            race_date="2026-12-20",
            venue_code="06",
            venue_name="中山",
            race_num=11,
            race_name="ディセンバーS",
            surface="turf",
            distance=1800,
            field_size=16,
            grade_class="OP",
            class_level=7,
            is_win5_leg=True,
            is_finished=True,
        )
        monkeypatch.setattr(collector, "fetch_kaisai_dates", _calendar_403)
        monkeypatch.setattr(
            collector,
            "fetch_race_list_for_date",
            lambda ds, **_kw: [dummy_item] if ds in {"2026-12-19", "2026-12-20"} else [],
        )

        found = collector.discover_kaisai_dates_in_range("2026-12-14", "2026-12-21")
        assert found == ["2026-12-19", "2026-12-20"]


class TestWin5CollectorCanceledAndWorkflowHardening:
    """H-2/H-3/H-5：WIN5払戻取得、中止レース再試行抑止、ワークフロー堅牢化、リポジトリ衛生検証。"""

    def test_collect_win5_payout_and_collect_date_canceled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = DatabaseRepository(tmp_path / "win5_collect.db")
        win5_html = """
        <html><body>
          <table class="Win5_Table">
            <tr>
              <th>的中馬番</th>
              <td>
                <div class="Win5_UmabanWrap">
                  <ul><li>1</li><li>15</li><li>8</li><li>16</li><li>13</li></ul>
                </div>
              </td>
            </tr>
            <tr class="Result"><th>払戻金</th><td>620万1500円</td></tr>
          </table>
          <table class="win5raceresult2">
            <tr>
              <td><a href="../race/result.html?race_id=202606050610">中山10R</a></td>
              <td><a href="../race/result.html?race_id=202609050611">阪神11R</a></td>
            </tr>
          </table>
        </body></html>
        """
        mock_client = MagicMock(spec=NetkeibaClient)
        mock_client.stats = MagicMock(cache_hits=0, network_requests=1)
        mock_client.get.return_value = CachedResponse(
            url="https://race.netkeiba.com/top/win5.html?date=20261220",
            cache_type="win5_result",
            status_code=200,
            content_type="text/html; charset=utf-8",
            encoding="utf-8",
            body_bytes=win5_html.encode("utf-8"),
            fetched_at="2026-12-21T00:00:00+00:00",
            from_cache=False,
        )

        collector = NetkeibaCollector(settings=Settings(), repo=repo, client=mock_client)
        # 202606050610 は確定済み、202606050612 は中止
        items = [
            RaceListItem(
                race_id="202606050610",
                race_date="2026-12-20",
                venue_code="06",
                venue_name="中山",
                race_num=10,
                race_name="北総S",
                surface="dirt",
                distance=1800,
                field_size=12,
                grade_class="3勝",
                class_level=5.0,
                is_win5_leg=True,
                is_finished=True,
                is_canceled=False,
            ),
            RaceListItem(
                race_id="202606050612",
                race_date="2026-12-20",
                venue_code="06",
                venue_name="中山",
                race_num=12,
                race_name="中止テスト",
                surface="turf",
                distance=1600,
                field_size=12,
                grade_class="2勝",
                class_level=4.0,
                is_win5_leg=False,
                is_finished=False,
                is_canceled=True,
            ),
        ]
        monkeypatch.setattr(collector, "fetch_race_list_for_date", lambda *_a, **_k: items)

        def _fake_result(race_id: str, race_date: str, **_kw: Any) -> tuple[int, int, int, int]:
            repo.upsert_race(
                {
                    "race_id": race_id,
                    "race_date": race_date,
                    "venue_code": "06",
                    "venue_name": "中山",
                    "race_num": 10,
                    "race_name": "北総S",
                    "surface": "dirt",
                    "distance": 1800,
                    "is_win5_leg": 1,
                    "is_finished": 1,
                }
            )
            return 12, 10, 0, 0

        monkeypatch.setattr(collector, "collect_race_result", _fake_result)

        outcome = collector.collect_date_with_retry(
            race_date="2026-12-20",
            min_race_num=9,
            max_race_num=12,
            include_past5=False,
            include_odds=False,
            only_finished=True,
            max_wait_minutes=30.0,
            retry_interval_seconds=60.0,
            sleep_fn=lambda _s: None,
        )
        assert outcome.succeeded is True
        assert outcome.attempts == 1
        assert outcome.value is not None
        assert outcome.value.canceled_race_ids == ["202606050612"]
        assert outcome.value.incomplete_race_ids == []
        assert outcome.value.win5_payouts_saved == 1

        with repo.connect() as conn:
            w5_row = conn.execute(
                "SELECT race_id, combination, payout_yen FROM payouts WHERE bet_type='win5';"
            ).fetchone()
            assert w5_row is not None
            assert w5_row["race_id"] == "202606050610"
            assert w5_row["combination"] == "1-15-8-16-13"
            assert int(w5_row["payout_yen"]) == 6_201_500

            canceled_row = conn.execute("SELECT race_status FROM races WHERE race_id='202606050612';").fetchone()
            assert canceled_row["race_status"] == "CANCELED"

    def test_workflows_hardened_and_repo_hygiene(self) -> None:
        wf_raw = (PROJECT_ROOT / ".github" / "workflows" / "weekend_predict.yml").read_text(encoding="utf-8")
        wf_doc = yaml.safe_load(wf_raw)
        assert isinstance(wf_doc, dict)
        assert "actions/cache/restore@v4" in wf_raw
        assert "actions/cache/save@v4" in wf_raw
        assert "always() && steps.plan.outputs.should_run == 'true'" in wf_raw
        assert "git pull --rebase --autostash origin main" in wf_raw
        assert "rm -rf docs/assets" in wf_raw
        assert "uses: actions/cache@v4" not in wf_raw

        dp_raw = (PROJECT_ROOT / ".github" / "workflows" / "deploy_pages.yml").read_text(encoding="utf-8")
        dp_doc = yaml.safe_load(dp_raw)
        assert isinstance(dp_doc, dict)
        assert "build" in dp_doc["jobs"] and "deploy" in dp_doc["jobs"]
        assert dp_doc["jobs"]["deploy"]["needs"] == "build"
        assert "ref: main" in dp_raw
        assert "git diff --name-only" in dp_raw
        assert "docs/" in dp_raw
        build_steps = [s.get("uses", "") for s in dp_doc["jobs"]["build"]["steps"]]
        deploy_steps = [s.get("uses", "") for s in dp_doc["jobs"]["deploy"]["steps"]]
        assert any("upload-pages-artifact" in u for u in build_steps)
        assert not any("upload-pages-artifact" in u for u in deploy_steps)
        assert any("deploy-pages" in u for u in deploy_steps)

        # scripts/ に誤複製ディレクトリが存在しないこと
        scripts_dir = PROJECT_ROOT / "scripts"
        for forbidden in ("src", "docs", "web", "tests", "config", ".github", "scripts", "buy_sokupat_jemi3.py"):
            assert not (scripts_dir / forbidden).exists(), f"scripts/{forbidden} は不要な複製です"

        # docs/assets/ の全ファイルが docs/index.html から参照されていること
        index_html = (PROJECT_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        for asset in (PROJECT_ROOT / "docs" / "assets").iterdir():
            if asset.is_file():
                assert asset.name in index_html, f"docs/assets/{asset.name} は index.html から未使用です"
