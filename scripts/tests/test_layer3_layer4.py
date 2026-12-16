"""Layer 3（ML＋キャリブレーション）＆Layer 4（1,000回モンテカルロ試走）の数学的整合性・直交性テスト。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jemi_yosou.backtest.metrics import evaluate_probabilities, normalize_race_probabilities
from jemi_yosou.config import load_settings
from jemi_yosou.features.registry_guard import FeatureRegistryGuard, OrthogonalityViolationError
from jemi_yosou.models.calibrator import select_best_calibrator
from jemi_yosou.simulation.monte_carlo import Layer4MonteCarloSimulator, MonteCarloParams
from jemi_yosou.simulation.pace_model import classify_running_style, parse_early_position_ratio


def _make_sample_race_l4_df(probs: list[float]) -> pd.DataFrame:
    n = len(probs)
    p = np.array(probs, dtype=float)
    p = p / p.sum()
    return pd.DataFrame(
        {
            "race_id": ["202606050811"] * n,
            "horse_id": [f"H{i:03d}" for i in range(1, n + 1)],
            "horse_name": [f"馬{i}" for i in range(1, n + 1)],
            "l3_latent_ability": np.log(p),
            "l3_base_win_prob": p,
            "l3_base_place_prob": np.minimum(p * 2.5, 0.9),
            "l4_frame_num": [(i % 8) + 1 for i in range(n)],
            "l4_horse_num": list(range(1, n + 1)),
            "l4_early_speed_index": np.linspace(0.1, 0.9, n),
            "l4_running_style": [classify_running_style(x) for x in np.linspace(0.1, 0.9, n)],
            "l4_field_size": [n] * n,
        }
    )


def test_gumbel_max_identity_proves_zero_distortion_when_l4_deltas_zero() -> None:
    """Layer 4 の展開・枠順・詰まり係数が 0 のとき、MC試走の1着確率が Layer 3 基礎勝率と数学的に一致する。"""
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    base_probs = [0.35, 0.25, 0.15, 0.10, 0.08, 0.04, 0.02, 0.01]
    race_df = _make_sample_race_l4_df(base_probs)

    sim = Layer4MonteCarloSimulator(
        guard=guard,
        params=MonteCarloParams(beta_pace=0.0, beta_draw=0.0, beta_traffic=0.0, gumbel_scale=1.0),
        n_trials=20000,
        random_seed=123,
    )
    res = sim.simulate_race("202606050811", "06", "turf", race_df)
    np.testing.assert_allclose(res.final_win_probs, np.array(base_probs), atol=0.012)


def test_monte_carlo_probability_axioms_and_reproducibility() -> None:
    """1,000回MC試走が確率公理（和=1.0 / 3着内和=3.0）とシード再現性100%を満たすことを検証。"""
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    race_df = _make_sample_race_l4_df([0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.05, 0.03, 0.01, 0.01])

    sim = Layer4MonteCarloSimulator(guard=guard, n_trials=1000, random_seed=42)
    r1 = sim.simulate_race("202605010111", "05", "turf", race_df)
    r2 = sim.simulate_race("202605010111", "05", "turf", race_df)

    np.testing.assert_array_equal(r1.final_win_probs, r2.final_win_probs)
    np.testing.assert_array_equal(r1.ranks_matrix, r2.ranks_matrix)
    assert r1.final_win_probs.sum() == pytest.approx(1.0, abs=1e-6)
    assert r1.final_top2_probs.sum() == pytest.approx(2.0, abs=1e-6)
    assert r1.final_place_probs.sum() == pytest.approx(3.0, abs=1e-6)
    assert np.all((r1.final_win_probs >= 0.0) & (r1.final_win_probs <= 1.0))

    # BOX的中確率の単調性チェック（5頭BOX >= 3頭単体）
    p_combo = r1.estimate_combo_prob("sanrenpuku", [1, 2, 3])
    p_box = r1.estimate_sanrenpuku_box_hit_prob([1, 2, 3, 4, 5])
    assert 0.0 <= p_combo <= p_box <= 1.0


def test_layer4_simulator_rejects_l1_or_odds_columns() -> None:
    """Layer 4 シミュレータへ L1特徴量やオッズを渡すと即座に直交違反例外が送出される。"""
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    race_df = _make_sample_race_l4_df([0.4, 0.3, 0.2, 0.1])
    race_df["l1_speed_index_race_rel"] = 55.0

    sim = Layer4MonteCarloSimulator(guard=guard, n_trials=200)
    with pytest.raises(OrthogonalityViolationError):
        sim.simulate_race("202606050811", "06", "turf", race_df)


def test_calibrator_improves_overconfident_probabilities() -> None:
    """過信（シャープすぎる）予測確率に対して Platt / Isotonic が LogLoss を改善することを検証。"""
    rng = np.random.default_rng(7)
    n = 1200
    true_p = rng.uniform(0.03, 0.35, size=n)
    y = (rng.random(size=n) < true_p).astype(int)
    # 意図的に過信させた予測確率
    overconfident_p = np.clip(true_p**0.45, 0.01, 0.98)
    rids = np.repeat(np.arange(n // 10), 10).astype(str)

    cal, rep = select_best_calibrator(
        cal_fit_probs=overconfident_p[:600],
        cal_fit_y=y[:600],
        cal_eval_probs=overconfident_p[600:],
        cal_eval_y=y[600:],
        cal_eval_race_ids=rids[600:],
        target_sum=1.0,
    )
    assert rep.selected_method in {"platt", "isotonic"}
    raw_ll = evaluate_probabilities(
        y[600:], normalize_race_probabilities(overconfident_p[600:], rids[600:], 1.0), rids[600:]
    ).log_loss
    cal_ll = evaluate_probabilities(y[600:], cal.transform(overconfident_p[600:], rids[600:]), rids[600:]).log_loss
    assert cal_ll <= raw_ll + 1e-6


def test_pace_position_ratio_parsing() -> None:
    assert parse_early_position_ratio("1-1-1-1", 16) == pytest.approx(0.0)
    assert parse_early_position_ratio("16-16-15-14", 16) == pytest.approx(1.0)
    assert classify_running_style(0.05) == "NIGE"
    assert classify_running_style(0.30) == "SENKO"
    assert classify_running_style(0.55) == "SASHI"
    assert classify_running_style(0.85) == "OIKOMI"
