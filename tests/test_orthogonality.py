"""直交分離アーキテクチャの重複ゼロ・レイヤー越境禁止テスト。"""

from __future__ import annotations

from pathlib import Path

import pytest

from jemi_yosou.config import load_settings
from jemi_yosou.features.registry_guard import (
    FeatureRegistryGuard,
    OrthogonalityViolationError,
)


def test_registry_has_zero_overlap() -> None:
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    report = guard.audit_zero_overlap()
    assert report["passed"] is True
    assert report["overlaps"] == []
    assert report["counts"]["L1"] > 0
    assert report["counts"]["L2"] > 0
    assert report["counts"]["L4"] > 0


def test_layer3_accepts_only_l1_and_l2() -> None:
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    valid_cols = guard.features_by_layer("L1") + guard.features_by_layer("L2")
    guard.validate_layer3_inputs(valid_cols)


@pytest.mark.parametrize(
    "forbidden_col",
    [
        "l4_frame_num",
        "l4_running_style",
        "l4_expected_pace_regime",
        "l4_traffic_block_risk",
        "ev_win_odds",
        "ev_popularity",
        "target_win",
        "unregistered_magic_feature",
    ],
)
def test_layer3_rejects_l4_odds_meta_and_unregistered(forbidden_col: str) -> None:
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    cols = ["l1_speed_index_race_rel", "l2_vis_trouble_score", forbidden_col]
    with pytest.raises(OrthogonalityViolationError):
        guard.validate_layer3_inputs(cols)


def test_layer4_accepts_l4_and_l3_outputs_only() -> None:
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    valid = ["l3_latent_ability", "l3_base_win_prob", "l4_frame_num", "l4_running_style"]
    guard.validate_layer4_inputs(valid)


@pytest.mark.parametrize("forbidden_col", ["l1_speed_index_race_rel", "l2_vis_trouble_score", "ev_win_odds"])
def test_layer4_rejects_recounting_l1_l2_or_odds(forbidden_col: str) -> None:
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    with pytest.raises(OrthogonalityViolationError):
        guard.validate_layer4_inputs(["l3_latent_ability", "l4_frame_num", forbidden_col])


def test_duplicate_feature_in_registry_fails(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_registry.yaml"
    bad_yaml.write_text(
        """
allowed_layers: [L1, L4]
features:
  - name: dup_feature
    owner_layer: L1
  - name: dup_feature
    owner_layer: L4
""",
        encoding="utf-8",
    )
    with pytest.raises(OrthogonalityViolationError):
        FeatureRegistryGuard(bad_yaml)
