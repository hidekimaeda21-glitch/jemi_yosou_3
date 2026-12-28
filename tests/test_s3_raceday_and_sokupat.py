"""S-3（当日馬体重・急変馬場の軽量再推論、即PAT DOM遷移・外部セレクタJSON・スクショ保存、通知、.bat）テスト。"""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.export.weekend_pipeline import (
    SimulationSnapshot,
    _compose_outputs_from_snapshot,
    refresh_live_odds_and_recompute,
)
from jemi_yosou.notify import notify_all, send_discord, send_line
from jemi_yosou.simulation.monte_carlo import RaceSimulationResult

JST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[1]


def _load_buy_mod():
    spec = importlib.util.spec_from_file_location("buy_sokupat_jemi3_s3", str(ROOT / "buy_sokupat_jemi3.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["buy_sokupat_jemi3_s3"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_sim(race_id: str, win_probs: list[float]) -> RaceSimulationResult:
    n = len(win_probs)
    horse_nums = np.arange(1, n + 1, dtype=np.int32)
    horse_ids = [f"H{i}" for i in range(1, n + 1)]
    wp = np.array(win_probs, dtype=np.float64)
    wp = wp / wp.sum()
    pp = np.clip(wp * 2.5, 0.05, 0.95)
    ranks = np.tile(np.arange(1, n + 1, dtype=np.uint8), (200, 1))
    return RaceSimulationResult(
        race_id=race_id,
        horse_nums=horse_nums,
        horse_ids=horse_ids,
        final_win_probs=wp,
        final_top2_probs=np.clip(wp * 1.8, 0.03, 0.90),
        final_place_probs=pp,
        traffic_risks=np.zeros(n, dtype=np.float64),
        draw_biases=np.zeros(n, dtype=np.float64),
        running_styles=["SENKO"] * n,
        early_speed_indices=np.linspace(0.6, 0.2, n),
        ranks_matrix=ranks,
        pace_summary={"n_trials": 200, "expected_pace": "MIDDLE"},
    )


def _setup_two_race_db(tmp_path: Path) -> tuple[Settings, DatabaseRepository, Path, str, str]:
    db_path = tmp_path / "data" / "test_s3.db"
    models_dir = tmp_path / "data" / "models"
    docs_dir = tmp_path / "docs"
    models_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(project_root=tmp_path)
    settings.paths.db_path = "data/test_s3.db"
    settings.paths.models_dir = "data/models"
    settings.paths.docs_dir = "docs"
    settings.paths.feature_registry_path = str((ROOT / "config" / "feature_registry.yaml").resolve())
    settings.paths.visual_features_path = str(tmp_path / "data" / "horse_features.json")
    settings.simulation.n_trials = 200

    repo = DatabaseRepository(db_path)
    rid_locked = "202612270609"  # 14:00 発走済み
    rid_up = "202612270611"  # 15:40 未発走

    for rid, rnum, st, tc, is_fin in (
        (rid_locked, 9, "14:00", "良", 1),
        (rid_up, 11, "15:40", "良", 0),
    ):
        repo.upsert_race(
            {
                "race_id": rid,
                "race_date": "2026-12-27",
                "venue_code": "06",
                "venue_name": "中山",
                "race_num": rnum,
                "race_name": f"テスト{rnum}R",
                "start_time": st,
                "surface": "turf",
                "distance": 1800,
                "track_condition": tc,
                "weather": "晴",
                "field_size": 8,
                "is_finished": is_fin,
            }
        )
        entries = [
            {
                "horse_num": hn,
                "frame_num": hn,
                "horse_id": f"{rid}_H{hn}",
                "horse_name": f"馬{hn}",
                "sex": "牡",
                "age": 4,
                "weight_carried": 56.0,
                "horse_weight": 480,
                "weight_diff": 0,
                "finish_status": "OK" if is_fin else "UPCOMING",
            }
            for hn in range(1, 9)
        ]
        repo.upsert_entries(rid, entries)

    return settings, repo, docs_dir, rid_locked, rid_up


def test_update_raceday_conditions_guards_finished_and_null_weights(tmp_path: Path) -> None:
    _, repo, _, rid_locked, rid_up = _setup_two_race_db(tmp_path)

    # 1) 確定済みレースは一切書き換えられない
    res_fin = repo.update_raceday_conditions(
        rid_locked,
        track_condition="不良",
        weather="雨",
        entry_updates=[{"horse_num": 1, "horse_weight": 510, "weight_diff": 30}],
    )
    assert res_fin["skipped_finished"] is True
    assert res_fin["has_changes"] is False
    with repo.connect() as conn:
        r_row = conn.execute("SELECT track_condition, weather FROM races WHERE race_id = ?;", (rid_locked,)).fetchone()
        e_row = conn.execute(
            "SELECT horse_weight, weight_diff FROM race_entries WHERE race_id = ? AND horse_num = 1;",
            (rid_locked,),
        ).fetchone()
    assert r_row["track_condition"] == "良"
    assert r_row["weather"] == "晴"
    assert e_row["horse_weight"] == 480
    assert e_row["weight_diff"] == 0

    # 2) 未確定レースで horse_weight=None を渡しても既存有効値(480)は上書きされない
    res_none = repo.update_raceday_conditions(
        rid_up,
        track_condition="良",
        entry_updates=[{"horse_num": 1, "horse_weight": None, "weight_diff": None}],
    )
    assert res_none["has_changes"] is False
    with repo.connect() as conn:
        e_row2 = conn.execute(
            "SELECT horse_weight FROM race_entries WHERE race_id = ? AND horse_num = 1;",
            (rid_up,),
        ).fetchone()
    assert e_row2["horse_weight"] == 480

    # 3) 馬場急変（良→重）＋当日馬体重発表（480→492/+12）は差分更新される
    res_upd = repo.update_raceday_conditions(
        rid_up,
        track_condition="重",
        weather="雨",
        entry_updates=[{"horse_num": 1, "horse_weight": 492, "weight_diff": 12}],
    )
    assert res_upd["skipped_finished"] is False
    assert res_upd["track_condition_changed"] is True
    assert res_upd["weights_updated"] == 1
    assert res_upd["has_changes"] is True


def test_refresh_odds_reinfer_updates_only_unlocked_and_falls_back_safely(tmp_path: Path) -> None:
    settings, repo, docs_dir, rid_locked, rid_up = _setup_two_race_db(tmp_path)

    # ダミーL3バンドルを保存（再学習なしで推論が走ることを検証）
    class _DummyBundle:
        feature_cols = ["l1_horse_age"]

        def predict_base_probabilities(self, df: pd.DataFrame, guard: Any) -> pd.DataFrame:
            n = len(df)
            # 馬番順ではなく分かりやすい更新後確率を返す（既存スナップショットと確実に差分が出る値）
            probs = np.linspace(0.28, 0.04, n)
            probs = probs / probs.sum()
            out = df[["race_id", "horse_id", "race_date"]].copy()
            out["l3_raw_win_prob"] = probs
            out["l3_raw_place_prob"] = np.clip(probs * 2.5, 0.05, 0.95)
            out["l3_base_win_prob"] = probs
            out["l3_base_place_prob"] = np.clip(probs * 2.5, 0.05, 0.95)
            out["l3_latent_ability"] = np.log(probs) - np.mean(np.log(probs))
            return out

    bundle_path = settings.models_dir_path / "latest_l3_bundle.pkl"
    bundle_path.write_bytes(b"MOCK_BUNDLE")

    sim_locked = _make_sim(rid_locked, [0.30, 0.20, 0.15, 0.12, 0.09, 0.06, 0.05, 0.03])
    sim_up = _make_sim(rid_up, [0.125] * 8)

    snap = SimulationSnapshot(
        dates=["2026-12-27"],
        created_at="2026-12-27T01:00:00+00:00",
        race_meta={
            rid_locked: {
                "race_id": rid_locked,
                "race_date": "2026-12-27",
                "venue_code": "06",
                "venue_name": "中山",
                "race_num": 9,
                "race_name": "テスト9R",
                "start_time": "14:00",
                "surface": "turf",
                "distance": 1800,
                "track_condition": "良",
                "weather": "晴",
                "is_finished": 1,
            },
            rid_up: {
                "race_id": rid_up,
                "race_date": "2026-12-27",
                "venue_code": "06",
                "venue_name": "中山",
                "race_num": 11,
                "race_name": "テスト11R",
                "start_time": "15:40",
                "surface": "turf",
                "distance": 1800,
                "track_condition": "良",
                "weather": "晴",
                "is_finished": 0,
            },
        },
        l3_probs_by_race={
            rid_locked: {i: (float(sim_locked.final_win_probs[i - 1]), 0.4) for i in range(1, 9)},
            rid_up: {i: (0.125, 0.375) for i in range(1, 9)},
        },
        horse_info_by_race={
            rid_locked: {
                i: {"horse_id": f"{rid_locked}_H{i}", "horse_name": f"馬{i}", "horse_weight": 480, "weight_diff": 0}
                for i in range(1, 9)
            },
            rid_up: {
                i: {"horse_id": f"{rid_up}_H{i}", "horse_name": f"馬{i}", "horse_weight": 480, "weight_diff": 0}
                for i in range(1, 9)
            },
        },
        sim_results={rid_locked: sim_locked, rid_up: sim_up},
        visual_notes_by_race={rid_locked: {}, rid_up: {}},
        l3_bundle_path=str(bundle_path),
    )
    snap_path = settings.models_dir_path / "latest_sim_snapshot.pkl"
    with snap_path.open("wb") as f:
        pickle.dump(snap, f)

    now_jst = datetime(2026, 12, 27, 14, 30, tzinfo=JST)
    # 発走前の既存 predictions.json を作成
    init_preds, _ = _compose_outputs_from_snapshot(
        snapshot=snap,
        odds_map={},
        now_jst=datetime(2026, 12, 27, 10, 0, tzinfo=JST),
    )
    (docs_dir / "predictions.json").write_text(json.dumps(init_preds, ensure_ascii=False), encoding="utf-8")
    locked_before = next(r for r in init_preds["races"] if r["race_id"] == rid_locked)

    # DB上の未発走レースのみ馬場急変（良→重）＋当日馬体重更新をシミュレート
    repo.update_raceday_conditions(
        rid_up,
        track_condition="重",
        weather="雨",
        entry_updates=[{"horse_num": 1, "horse_weight": 496, "weight_diff": 16}],
    )

    with patch("jemi_yosou.models.lgbm_trainer.Layer3ModelBundle.load", return_value=_DummyBundle()):
        res = refresh_live_odds_and_recompute(
            settings=settings,
            skip_network=True,
            reinfer_raceday=True,
            output_dir=docs_dir,
            repo=repo,
            now_jst=now_jst,
        )

    assert res["locked_races"] == 1
    assert res["reinferred_races"] == 1

    after_preds = json.loads((docs_dir / "predictions.json").read_text(encoding="utf-8"))
    locked_after = next(r for r in after_preds["races"] if r["race_id"] == rid_locked)
    up_after = next(r for r in after_preds["races"] if r["race_id"] == rid_up)

    # 発走済みロックレースは1バイトも予想確率・BUY判定が変わらない
    assert locked_after["action"] == locked_before["action"]
    assert locked_after["horses"] == locked_before["horses"]
    assert locked_after["is_locked_after_post"] is True

    # 未発走レースのみ馬場・馬体重が反映され、L3/L4確率が軽量再推論されている
    assert up_after["track_condition"] == "重"
    assert up_after["horses"][0]["horse_weight"] == 496
    assert up_after["horses"][0]["weight_diff"] == 16
    assert up_after["horses"][0]["l3_base_win_prob"] != pytest.approx(0.125, abs=1e-3)

    # 馬体重未発表・取得エラー時でも例外なく既存予想を維持するフォールバック検証
    with patch(
        "jemi_yosou.scraper.collector.NetkeibaCollector.refresh_race_shutuba_conditions",
        return_value={"race_id": rid_up, "fetched": False, "has_changes": False, "error": "timeout"},
    ), patch(
        "jemi_yosou.scraper.collector.NetkeibaCollector.collect_race_odds",
        side_effect=RuntimeError("network down"),
    ):
        res_fb = refresh_live_odds_and_recompute(
            settings=settings,
            skip_network=False,
            reinfer_raceday=True,
            output_dir=docs_dir,
            repo=repo,
            now_jst=now_jst,
        )
    assert res_fb["reinferred_races"] == 0


def test_load_sokupat_selectors_and_error_guards(tmp_path: Path) -> None:
    mod = _load_buy_mod()
    # 実ファイル読み込み
    loaded = mod.load_sokupat_selectors(ROOT / "config" / "sokupat_selectors.json")
    assert "venue_btn_template" in loaded
    assert loaded["bet_type_values"]["wide"] == "5"
    assert loaded["bet_method_values"]["formation"] == "4"

    # 未存在ファイルは内蔵既定値へ安全フォールバック
    fb = mod.load_sokupat_selectors(tmp_path / "missing.json")
    assert fb["login_url"] == mod.SOKUPAT_CONFIG["login_url"]

    # 壊れたJSONは安全停止例外
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(mod.SafetyAbortError):
        mod.load_sokupat_selectors(bad_json)


class _FakeLocator:
    def __init__(self, page: "_FakePage", selector: str) -> None:
        self._page = page
        self._selector = selector
        self.first = self

    def count(self) -> int:
        return self._page.selector_counts.get(self._selector, 1)

    def click(self) -> None:
        self._page.actions.append(("click", self._selector))

    def fill(self, val: str) -> None:
        self._page.actions.append(("fill", self._selector, val))

    def select_option(self, val: str) -> None:
        self._page.actions.append(("select", self._selector, val))


class _FakePage:
    def __init__(self, selector_counts: dict[str, int] | None = None) -> None:
        self.actions: list[tuple[Any, ...]] = []
        self.selector_counts = selector_counts or {}

    def locator(self, selector: str) -> _FakeLocator:
        return _FakeLocator(self, selector)

    def fill(self, selector: str, val: str) -> None:
        self.actions.append(("page_fill", selector, val))

    def click(self, selector: str) -> None:
        self.actions.append(("page_click", selector))

    def screenshot(self, path: str, full_page: bool = True) -> None:
        Path(path).write_bytes(b"PNG_DUMMY")
        self.actions.append(("screenshot", path))


def test_sokupat_executor_dom_flow_and_screenshots(tmp_path: Path) -> None:
    mod = _load_buy_mod()
    creds = mod.SokuPatCredentials("inet", "12345678", "1234", "5678")
    selectors = mod.load_sokupat_selectors(ROOT / "config" / "sokupat_selectors.json")

    # 1) quant_wide (DRY_RUN=True): 確定ボタン未クリック＋スクショ保存＋重複履歴未書込
    p_wide = _FakePage()
    ex_dry = mod.SokuPatExecutor(
        creds, dry_run=True, selectors=selectors, screenshot_dir=tmp_path / "shots"
    )
    order_qw = mod.RacePurchaseOrder(
        race_date="2026-12-27",
        race_no=11,
        venue="中山",
        race_name="有馬記念",
        start_time="15:40",
        rank="A",
        confidence=80.0,
        action="BUY",
        box_numbers=[],
        bet_type="quant_wide",
        points=2,
        unit_yen=500,
        total_yen=1000,
        expected_ev=1.45,
        race_id="202606050811",
        combinations=["1-3", "2-8"],
        ticket_stakes={"1-3": 500, "2-8": 500},
    )
    ex_dry._place_main_race_order(p_wide, order_qw, history_dir=tmp_path / "logs")
    assert any(a[0] == "select" and a[2] == "5" for a in p_wide.actions)  # wide
    assert any(a[0] == "select" and a[2] == "1" for a in p_wide.actions)  # normal
    assert any(a[0] == "fill" and a[2] == "5" for a in p_wide.actions)  # 500円 = 5枚
    assert len(ex_dry.saved_screenshots) == 1
    assert ex_dry.saved_screenshots[0].exists()
    assert not any(a[0] == "page_click" and a[1] == selectors["final_confirm_btn"] for a in p_wide.actions)

    # 2) sanrenpuku_form_12 (DRY_RUN=True): 列1/2/3の選択と100円枚数"1"を検証
    p_f12 = _FakePage()
    order_f12 = mod.RacePurchaseOrder(
        race_date="2026-12-27",
        race_no=11,
        venue="中山",
        race_name="有馬記念",
        start_time="15:40",
        rank="A",
        confidence=80.0,
        action="BUY",
        box_numbers=[1, 2, 3, 4, 5, 6, 7],
        bet_type="sanrenpuku_form_12",
        points=12,
        unit_yen=100,
        total_yen=1200,
        expected_ev=1.22,
        race_id="202606050811",
        formation_cols=[[1], [2, 3, 4], [2, 3, 4, 5, 6, 7]],
    )
    ex_dry._place_main_race_order(p_f12, order_f12, history_dir=tmp_path / "logs")
    assert any(a[0] == "select" and a[2] == "7" for a in p_f12.actions)  # sanrenpuku
    assert any(a[0] == "select" and a[2] == "4" for a in p_f12.actions)  # formation
    assert any("col1" in str(a[1]) for a in p_f12.actions if a[0] == "click")
    assert any("col2" in str(a[1]) for a in p_f12.actions if a[0] == "click")
    assert any("col3" in str(a[1]) for a in p_f12.actions if a[0] == "click")
    assert any(a[0] == "fill" and a[2] == "1" for a in p_f12.actions)
    assert len(ex_dry.saved_screenshots) == 2

    # 3) sanrenpuku_box_5 (dry_run=False): 最終金額確認・確定クリック・重複履歴記録を検証
    p_box = _FakePage()
    ex_live = mod.SokuPatExecutor(
        creds, dry_run=False, selectors=selectors, screenshot_dir=tmp_path / "shots"
    )
    order_box = mod.RacePurchaseOrder(
        race_date="2026-12-27",
        race_no=11,
        venue="中山",
        race_name="有馬記念",
        start_time="15:40",
        rank="A",
        confidence=80.0,
        action="BUY",
        box_numbers=[1, 2, 3, 4, 5],
        bet_type="sanrenpuku_box_5",
        points=10,
        unit_yen=100,
        total_yen=1000,
        expected_ev=1.18,
        race_id="202606050811",
    )
    hist_dir = tmp_path / "live_logs"
    ex_live._place_main_race_order(p_box, order_box, history_dir=hist_dir)
    assert any(a[0] == "select" and a[2] == "3" for a in p_box.actions)  # box
    assert any(a[0] == "page_fill" and a[2] == "1000" for a in p_box.actions)
    assert any(a[0] == "page_click" and a[1] == selectors["final_confirm_btn"] for a in p_box.actions)
    assert "race:202606050811:sanrenpuku_box_5" in mod._load_already_bought_keys("2026-12-27", hist_dir)


def test_notify_module_skips_unconfigured_and_handles_mock_http(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("DISCORD_WEBHOOK_URL", "LINE_CHANNEL_ACCESS_TOKEN", "LINE_USER_ID", "LINE_NOTIFY_TOKEN"):
        monkeypatch.delenv(k, raising=False)

    res_skip = notify_all("buy_detected", "テスト", "本文")
    assert res_skip == {"discord": "skipped_unconfigured", "line": "skipped_unconfigured"}

    sent_reqs: list[Any] = []

    class _FakeResp:
        status = 200

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 10.0) -> _FakeResp:
        sent_reqs.append(req)
        return _FakeResp()

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        assert send_discord("テスト本文", webhook_url="https://discord.example/hook", title="タイトル") == "sent"
        assert (
            send_line(
                "LINE本文",
                channel_access_token="dummy_tok",
                user_id="U12345",
                title="通知",
            )
            == "sent"
        )

    assert len(sent_reqs) == 2
    assert json.loads(sent_reqs[0].data.decode("utf-8"))["content"].startswith("**タイトル**")
    assert sent_reqs[1].get_header("Authorization") == "Bearer dummy_tok"
    assert json.loads(sent_reqs[1].data.decode("utf-8"))["to"] == "U12345"

    # HTTP失敗でも例外を出さず error:... を返す
    with patch("urllib.request.urlopen", side_effect=OSError("network fail")):
        err_res = send_discord("本文", webhook_url="https://discord.example/hook")
    assert err_res.startswith("error:")


def test_windows_bat_launchers_crlf_and_cp932() -> None:
    dry_path = ROOT / "run_jemi3_dryrun.bat"
    live_path = ROOT / "run_jemi3_live.bat"
    assert dry_path.exists()
    assert live_path.exists()

    for p in (dry_path, live_path):
        raw = p.read_bytes()
        assert b"\r\n" in raw
        # 単独 LF が混入していないこと
        assert b"\n" not in raw.replace(b"\r\n", b"")
        # Windows cmd.exe 行崩れ防止のため chcp 65001 を含めないこと
        assert b"chcp 65001" not in raw
        # Shift-JIS (CP932) で厳密にデコードできること
        text = raw.decode("cp932")
        assert "set PYTHONUTF8=1" in text
        assert "buy_sokupat_jemi3.py" in text

    assert "--simulate-only" in dry_path.read_bytes().decode("cp932")
    live_txt = live_path.read_bytes().decode("cp932")
    assert "YES" in live_txt
    assert "--execute" in live_txt
