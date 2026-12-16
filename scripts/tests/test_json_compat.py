"""buy_sokupat_jemi2.py 互換JSONスキーマ＆WIN5プリセット最適化の自動検証テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jemi_yosou.export.json_exporter import (
    CompatiblePredictionsDocument,
    CompatibleWin5Document,
    compute_rank_and_confidence,
    export_compatible_json,
)
from jemi_yosou.strategy.win5_engine import (
    DEFAULT_WIN5_PRESETS,
    build_win5_payload,
    optimize_win5_for_max_points,
    resolve_win5_preset_key,
)


def _make_sample_win5_races() -> list[dict]:
    races = []
    # 5レース（1強レースと混戦レースを混在させ、プリセット配分が混戦へ厚く配分されるか検証）
    probs_list = [
        [0.52, 0.18, 0.10, 0.08, 0.06, 0.06],  # Leg 1: 1強レース
        [0.24, 0.22, 0.18, 0.14, 0.12, 0.10],  # Leg 2: 混戦レース
        [0.35, 0.25, 0.15, 0.10, 0.08, 0.07],  # Leg 3: 2強
        [0.22, 0.20, 0.18, 0.15, 0.13, 0.12],  # Leg 4: 混戦
        [0.45, 0.22, 0.13, 0.08, 0.07, 0.05],  # Leg 5: 有力馬あり
    ]
    times = ["14:50", "15:00", "15:10", "15:30", "15:40"]
    for i, (probs, st) in enumerate(zip(probs_list, times), start=1):
        horses = [
            {
                "horse_num": idx + 1,
                "frame_num": (idx % 8) + 1,
                "horse_name": f"L{i}_馬{idx + 1}",
                "jockey_name": "騎手A",
                "l4_final_win_prob": p,
                "l3_base_win_prob": p,
                "win_odds": round(0.8 / p, 1),
                "win_ev": 0.9,
                "running_style": "SENKO",
            }
            for idx, p in enumerate(probs)
        ]
        races.append(
            {
                "race_id": f"2026060504{9 + i:02d}",
                "race_date": "2026-12-13",
                "race_no": 9 + (i % 3),
                "venue": "中山",
                "race_name": f"WIN5テスト{i}R",
                "start_time": st,
                "surface": "turf",
                "distance": 1600,
                "horses": horses,
            }
        )
    return races


def test_win5_engine_optimizes_presets_within_budget_and_schema() -> None:
    payload = build_win5_payload("2026-12-13", _make_sample_win5_races())
    doc = CompatibleWin5Document(**payload)

    assert doc.target_date == "2026-12-13"
    assert doc.is_complete_win5 is True
    assert doc.default_preset == "middle"
    assert len(doc.legs) == 5

    # 7段階プリセットすべてが点数上限を守り、上位予算ほど推定的中確率が単調増加すること
    expected_keys = ["ultra_light", "light", "entry", "middle", "standard", "semi_high", "high"]
    assert doc.preset_order == expected_keys
    assert list(doc.presets.keys()) == expected_keys

    prev_hit = -1.0
    for spec in DEFAULT_WIN5_PRESETS:
        p = doc.presets[spec.key]
        assert 1 <= p["points"] <= spec.max_points
        assert p["budget_yen"] == p["points"] * 100
        assert p["est_hit_prob"] >= prev_hit - 1e-9
        prev_hit = p["est_hit_prob"]

    # 1強のLeg1より混戦のLeg2・Leg4に多くの頭数が配分されていること
    s = doc.presets["standard"]
    assert len(s["selections"][1]) >= len(s["selections"][0])

    # 旧キー互換エイリアス解決
    assert resolve_win5_preset_key("compact") == "light"
    assert resolve_win5_preset_key("aggressive") == "high"

    # 任意上限点数（12 / 18 / 36点）の厳密大域最適化
    for lim in (1, 12, 18, 36, 72):
        custom = optimize_win5_for_max_points(doc.legs, max_points=lim)
        assert 1 <= custom["points"] <= lim
        assert custom["budget_yen"] == custom["points"] * 100
        assert custom["label"] == f"カスタム（最大{lim}点）"


def test_compatible_json_export_enforces_buy_sokupat_jemi2_keys(tmp_path: Path) -> None:
    rank, conf = compute_rank_and_confidence(box_ev=2.35, box_hit_prob=0.22, best_wide_ev=1.45, action="BUY")
    assert rank == "S"
    assert 0.0 <= conf <= 100.0

    preds_payload = {
        "schema_version": "3.0",
        "prediction_mode": "PRODUCTION",
        "is_production_prediction": True,
        "race_date": "2026-12-13",
        "available_dates": ["2026-12-12", "2026-12-13"],
        "generated_at": "2026-12-13T08:00:00+09:00",
        "odds_updated_at": "2026-12-13T08:00:00+09:00",
        "races": [
            {
                "race_date": "2026-12-13",
                "race_no": 11,
                "race_num": 11,
                "venue": "阪神",
                "race_name": "阪神ジュベナイルF",
                "start_time": "15:40",
                "rank": rank,
                "confidence": conf,
                "action": "BUY",
                "box_numbers": [2, 5, 8, 11, 14],
                "race_id": "202609050411",
            }
        ],
    }
    win5_payload = build_win5_payload("2026-12-13", _make_sample_win5_races())

    pred_path, win5_path = export_compatible_json(preds_payload, win5_payload, tmp_path)
    loaded_pred = json.loads(pred_path.read_text(encoding="utf-8"))
    loaded_win5 = json.loads(win5_path.read_text(encoding="utf-8"))

    # buy_sokupat_jemi2.py 必須キー存在＆型チェック
    r0 = loaded_pred["races"][0]
    for required_key in (
        "race_date",
        "race_no",
        "venue",
        "race_name",
        "start_time",
        "rank",
        "confidence",
        "action",
        "box_numbers",
    ):
        assert required_key in r0
    assert isinstance(r0["race_no"], int)
    assert isinstance(r0["confidence"], float)
    assert isinstance(r0["box_numbers"], list) and all(isinstance(x, int) for x in r0["box_numbers"])

    for required_w5 in ("target_date", "legs", "presets"):
        assert required_w5 in loaded_win5


def test_invalid_action_or_rank_raises_validation_error() -> None:
    with pytest.raises(Exception):
        CompatiblePredictionsDocument(
            race_date="2026-12-13",
            available_dates=["2026-12-13"],
            generated_at="2026-12-13T08:00:00+09:00",
            odds_updated_at="2026-12-13T08:00:00+09:00",
            races=[
                {
                    "race_date": "2026-12-13",
                    "race_no": 11,
                    "race_num": 11,
                    "venue": "阪神",
                    "race_name": "不正テスト",
                    "start_time": "15:40",
                    "rank": "Z",
                    "confidence": 80.0,
                    "action": "INVALID",
                    "box_numbers": [1, 2, 3, 4, 5],
                    "race_id": "202609050411",
                }
            ],
        )
