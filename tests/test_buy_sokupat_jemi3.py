"""ジェミ予想3専用 buy_sokupat_jemi3.py・週末日付解決・GitHub Actions YAML の検証テスト。"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_buy_sokupat_jemi3_defaults_to_dry_run_and_reads_live_docs(tmp_path: Path) -> None:
    mod = _load_module("buy_sokupat_jemi3", ROOT / "buy_sokupat_jemi3.py")
    assert mod.DRY_RUN is True
    assert mod.MAX_PER_RACE_YEN == 1_900
    assert mod.WIDE_NAGASHI3_UNIT_YEN == 300
    assert mod.BOX5_UNIT_YEN == 100

    preds = mod.load_json_source(ROOT / "docs" / "predictions.json")
    live_date = str(preds["race_date"])
    live_rdate, live_orders, live_skipped = mod.build_race_orders(
        preds,
        target_date=live_date,
        buy_mode="main_only",
        sanrenpuku_type="box5",
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert live_rdate == live_date
    assert len(live_skipped) >= 1
    if not live_orders:
        live_races_on_date = [r for r in preds.get("races", []) if r.get("race_date") == live_date]
        assert len(live_skipped) >= len(live_races_on_date)
        preds = {
            "prediction_mode": "PRODUCTION",
            "is_production_prediction": True,
            "race_date": live_date,
            "races": [
                {
                    "race_id": "202612260609",
                    "race_date": live_date,
                    "race_no": 9,
                    "venue": "中山",
                    "race_name": "テストBUYレース",
                    "start_time": "14:20",
                    "rank": "A",
                    "confidence": 75.0,
                    "action": "BUY",
                    "main_action": "BUY",
                    "box_numbers": [1, 2, 3, 4, 5],
                    "wide_nagashi3_bet": {
                        "action": "BUY",
                        "axis_horse_num": 1,
                        "partner_horse_nums": [2, 3, 4],
                        "points": 3,
                        "unit_yen": 300,
                        "cost_yen": 900,
                        "expected_value": 1.35,
                        "hit_prob": 0.45,
                        "tickets": [
                            {"combination": "1-2", "odds": 3.0, "stake_yen": 300},
                            {"combination": "1-3", "odds": 4.0, "stake_yen": 300},
                            {"combination": "1-4", "odds": 5.0, "stake_yen": 300},
                        ],
                    },
                    "baseline_bet": {
                        "action": "BUY",
                        "cost_yen": 1000,
                        "expected_value": 1.85,
                        "hit_prob": 0.15,
                    },
                },
                {
                    "race_id": "202612260610",
                    "race_date": live_date,
                    "race_no": 10,
                    "venue": "中山",
                    "race_name": "テストSKIPレース",
                    "start_time": "15:01",
                    "rank": "C",
                    "confidence": 5.0,
                    "action": "SKIP",
                    "main_action": "SKIP",
                    "box_numbers": [],
                },
            ],
        }

    rdate, orders, skipped = mod.build_race_orders(
        preds,
        target_date=live_date,
        buy_mode="main_only",
        sanrenpuku_type="box5",
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert rdate == live_date
    assert len(orders) >= 1
    for o in orders:
        assert o.action == "BUY"
        if o.bet_type == "wide_nagashi_3":
            assert o.points == 3
            assert o.unit_yen == 300
            assert o.total_yen == 900
            assert o.axis_horse_num is not None
            assert len(o.partner_horse_nums) == 3
            assert len(o.combinations) == 3
        elif o.bet_type == "sanrenpuku_box_5":
            assert o.points == 10
            assert o.unit_yen == 100
            assert o.total_yen == 1000
            assert len(o.box_numbers) == 5
        else:
            pytest.fail(f"unexpected bet_type: {o.bet_type}")
    assert len(skipped) >= 1

    # --bet-filter=wide / box5 の絞り込み検証
    _, wide_only, _ = mod.build_race_orders(
        preds,
        target_date=live_date,
        buy_mode="main_only",
        sanrenpuku_type="box5",
        bet_filter="wide",
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert all(o.bet_type == "wide_nagashi_3" for o in wide_only)
    _, box5_only, _ = mod.build_race_orders(
        preds,
        target_date=live_date,
        buy_mode="main_only",
        sanrenpuku_type="box5",
        bet_filter="box5",
        check_post_time=False,
        history_dir=tmp_path,
    )
    assert all(o.bet_type == "sanrenpuku_box_5" for o in box5_only)
    assert len(wide_only) + len(box5_only) == len(orders)

    w5 = mod.load_json_source(ROOT / "docs" / "win5.json")
    live_w5_date = str(w5["target_date"])
    if not w5.get("is_complete_win5") or len(w5.get("legs", [])) != 5:
        w5_date_live, w5_order_live, w5_skipped_live = mod.build_win5_order(
            w5, preset_key="standard", history_dir=tmp_path
        )
        assert w5_date_live == live_w5_date
        assert w5_order_live is None
        assert any("SKIP (WIN5)" in s for s in w5_skipped_live)
        from jemi_yosou.strategy.win5_engine import build_win5_payload

        sample_races = [
            {
                "race_id": f"2026122600{i:02d}",
                "race_date": "2026-12-26",
                "race_no": 8 + i,
                "venue": "中山",
                "race_name": f"WIN5テスト{i}R",
                "start_time": f"14:{20 + i * 15:02d}",
                "surface": "turf",
                "distance": 1600,
                "horses": [
                    {
                        "horse_num": h,
                        "frame_num": h,
                        "horse_name": f"馬{h}",
                        "jockey_name": "騎手A",
                        "l4_final_win_prob": p,
                        "l3_base_win_prob": p,
                        "win_odds": round(0.8 / p, 1),
                        "win_ev": 0.9,
                        "running_style": "SENKO",
                    }
                    for h, p in enumerate([0.32, 0.24, 0.16, 0.12, 0.09, 0.07], start=1)
                ],
            }
            for i in range(1, 6)
        ]
        w5 = build_win5_payload("2026-12-26", sample_races)
        live_w5_date = "2026-12-26"

    w5_date, w5_order, _ = mod.build_win5_order(w5, preset_key="standard", history_dir=tmp_path)
    assert w5_date == live_w5_date
    assert w5_order is not None
    assert w5_order.points == 48
    assert w5_order.budget_yen == 4800

    # 7段階プリセットすべて＋旧エイリアス＋任意上限点数（--win5-max-points）を検証
    for key, lim in (
        ("ultra_light", 8),
        ("light", 16),
        ("entry", 24),
        ("middle", 32),
        ("standard", 48),
        ("semi_high", 64),
        ("high", 96),
        ("compact", 16),
        ("aggressive", 96),
    ):
        _, ord_p, _ = mod.build_win5_order(w5, preset_key=key, history_dir=tmp_path)
        assert ord_p is not None
        assert 1 <= ord_p.points <= lim
        assert ord_p.budget_yen == ord_p.points * 100

    _, ord_custom, _ = mod.build_win5_order(w5, max_points=24, history_dir=tmp_path)
    assert ord_custom is not None
    assert ord_custom.preset_key == "custom_24"
    assert 1 <= ord_custom.points <= 24
    assert ord_custom.budget_yen == ord_custom.points * 100

    with pytest.raises(mod.SafetyAbortError):
        mod.build_win5_order(w5, max_points=0, history_dir=tmp_path)
    with pytest.raises(mod.SafetyAbortError):
        mod.build_win5_order(w5, max_points=97, history_dir=tmp_path)


def test_buy_sokupat_jemi3_blocks_oracle_replay_and_overbudget(tmp_path: Path) -> None:
    mod = _load_module("buy_sokupat_jemi3", ROOT / "buy_sokupat_jemi3.py")

    oracle_payload = {
        "prediction_mode": "TEST_ORACLE_REPLAY",
        "is_production_prediction": False,
        "race_date": "2026-12-13",
        "races": [],
    }
    with pytest.raises(mod.SafetyAbortError):
        mod.build_race_orders(oracle_payload, history_dir=tmp_path)

    # 1日予算上限超過の安全ブレーカー
    big_plan = mod.ExecutionPlan(
        mode="races",
        dry_run=True,
        target_date="2026-12-13",
        race_orders=[
            mod.RacePurchaseOrder(
                race_date="2026-12-13",
                race_no=11,
                venue="中山",
                race_name="テスト",
                start_time="15:30",
                rank="S",
                confidence=90.0,
                action="BUY",
                box_numbers=[1, 2, 3, 4, 5],
                total_yen=25_000,
            )
        ],
    )
    with pytest.raises(mod.SafetyAbortError):
        mod.validate_daily_budget(big_plan, max_daily_budget_yen=20_000)


def test_buy_sokupat_jemi3_requires_env_credentials_and_masks_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module("buy_sokupat_jemi3", ROOT / "buy_sokupat_jemi3.py")
    for k in ("SOKUPAT_INET_ID", "SOKUPAT_SUBSCRIBER_NO", "SOKUPAT_PIN", "SOKUPAT_PARS_NO"):
        monkeypatch.delenv(k, raising=False)

    with pytest.raises(mod.SafetyAbortError):
        mod.load_credentials_from_env()

    creds = mod.SokuPatCredentials("secret_inet", "12345678", "9999", "8888")
    assert "secret_inet" not in repr(creds)
    assert "9999" not in repr(creds)


def test_resolve_weekend_dates_jst() -> None:
    mod = _load_module("resolve_weekend_dates", ROOT / "scripts" / "resolve_weekend_dates.py")
    jst = timezone(timedelta(hours=9))

    # 金曜夜 -> 翌日の土日
    fri = datetime(2026, 12, 18, 21, 0, tzinfo=jst)
    assert mod.resolve_target_dates("predict", fri) == ["2026-12-19", "2026-12-20"]

    # 日曜朝 -> 前日土曜＋当日日曜
    sun = datetime(2026, 12, 20, 8, 30, tzinfo=jst)
    assert mod.resolve_target_dates("refresh-odds", sun) == ["2026-12-19", "2026-12-20"]

    # 月曜朝 -> 直近終了した土日
    mon = datetime(2026, 12, 21, 7, 0, tzinfo=jst)
    assert mod.resolve_target_dates("collect-results", mon) == ["2026-12-19", "2026-12-20"]


def test_github_workflows_are_valid_yaml() -> None:
    for wf in ("weekend_predict.yml", "deploy_pages.yml"):
        p = ROOT / ".github" / "workflows" / wf
        assert p.exists()
        raw = p.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw)
        assert isinstance(parsed, dict)
        assert "jobs" in parsed
        if wf == "weekend_predict.yml":
            assert "jemi settle-performance" in raw
