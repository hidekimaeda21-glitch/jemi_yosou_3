"""Layer 2 映像定性DBのタイムディケイ（60日100%/90日50%/91日以降0%）＆未来リーク防止テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jemi_yosou.features.layer2_visual import (
    VisualFeatureStore,
    compute_time_decay_weight,
)


@pytest.mark.parametrize(
    "note_date,target_date,expected",
    [
        ("2026-01-01", "2026-01-02", 1.0),  # 1日前 -> 100%
        ("2026-01-01", "2026-03-02", 1.0),  # ちょうど60日前 -> 100%
        ("2026-01-01", "2026-03-03", 0.5),  # 61日前 -> 50%
        ("2026-01-01", "2026-04-01", 0.5),  # ちょうど90日前 -> 50%
        ("2026-01-01", "2026-04-02", 0.0),  # 91日前 -> 0%
        ("2026-01-01", "2026-01-01", 0.0),  # 当日（レース後メモ混入防止）-> 0%
        ("2026-02-01", "2026-01-15", 0.0),  # 未来日付メモ（リーク防止）-> 0%
    ],
)
def test_time_decay_boundaries(note_date: str, target_date: str, expected: float) -> None:
    assert compute_time_decay_weight(note_date, target_date) == expected


def test_visual_store_applies_decay_and_blocks_future_notes(tmp_path: Path) -> None:
    json_file = tmp_path / "horse_features.json"
    json_file.write_text(
        json.dumps(
            {
                "schema_version": "3.0",
                "entries": [
                    {
                        "horse_id": "2022100001",
                        "horse_name": "テスト馬",
                        "note_date": "2026-01-10",
                        "trouble_score": 2.0,
                        "wide_loss_score": 1.0,
                        "memo": "直線詰まり",
                    },
                    {
                        "horse_id": "2022100001",
                        "horse_name": "テスト馬",
                        "note_date": "2026-04-10",  # 対象日(2026-03-20)より未来
                        "trouble_score": 3.0,
                        "memo": "未来のメモ（リーク遮断対象）",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store = VisualFeatureStore(json_file)

    # 2026-03-20 は 2026-01-10 から 69日後 -> 50%ディケイ適用、未来メモは完全無視
    feats = store.build_features_for_horse("2022100001", "2026-03-20")
    assert feats["l2_vis_trouble_score"] == pytest.approx(1.0)
    assert feats["l2_vis_wide_loss_score"] == pytest.approx(0.5)
    assert feats["l2_vis_has_active_note"] == 1.0

    # 91日以降（2026-04-11）は 2026-01-10 が失効、2026-04-10 は1日前で100%
    feats_later = store.build_features_for_horse("2022100001", "2026-04-11")
    assert feats_later["l2_vis_trouble_score"] == pytest.approx(3.0)
    assert feats_later["l2_vis_wide_loss_score"] == pytest.approx(0.0)
