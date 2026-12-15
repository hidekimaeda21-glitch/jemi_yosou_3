"""買い目最適化・確定払戻金1円単位オラクル精算・ドローダウン・SHAP分析の自動テスト。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jemi_yosou.backtest.shap_analyzer import compute_global_shap_summary
from jemi_yosou.backtest.walk_forward import compute_strategy_ledger_metrics
from jemi_yosou.config import load_settings
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.models.lgbm_trainer import Layer3Trainer
from jemi_yosou.simulation.monte_carlo import Layer4MonteCarloSimulator
from jemi_yosou.simulation.pace_model import classify_running_style
from jemi_yosou.strategy.bet_optimizer import (
    StrategyConfigParams,
    build_pair_ev_decision,
    build_sanrenpuku_box5_decision,
    build_sanrenpuku_formation_ev_decision,
    build_tansho_ev_decision,
)
from jemi_yosou.strategy.ev_calculator import (
    BetTicket,
    RaceBetDecision,
    settle_tickets_against_payouts,
)


def _sample_sim_result():
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    probs = np.array([0.28, 0.20, 0.16, 0.12, 0.09, 0.06, 0.05, 0.04], dtype=float)
    n = len(probs)
    df = pd.DataFrame(
        {
            "race_id": ["202506050811"] * n,
            "horse_id": [f"H{i}" for i in range(1, n + 1)],
            "horse_name": [f"馬{i}" for i in range(1, n + 1)],
            "l3_latent_ability": np.log(probs),
            "l3_base_win_prob": probs,
            "l3_base_place_prob": np.minimum(probs * 2.5, 0.9),
            "l4_frame_num": list(range(1, n + 1)),
            "l4_horse_num": [1, 2, 4, 5, 8, 9, 10, 12],
            "l4_early_speed_index": np.linspace(0.1, 0.85, n),
            "l4_running_style": [classify_running_style(x) for x in np.linspace(0.1, 0.85, n)],
            "l4_field_size": [n] * n,
        }
    )
    sim = Layer4MonteCarloSimulator(guard=guard, n_trials=1000, random_seed=42)
    return sim.simulate_race("202506050811", "06", "turf", df)


def test_arima_kinen_oracle_payout_settlement_exact_to_1_yen() -> None:
    """2025有馬記念の確定払戻金（単勝380/馬連22520/ワイド3通り/3連複16580）を1円単位で正確に精算できることを検証。"""
    arima_payouts = {
        "tansho": {"4": 380},
        "umaren": {"4-10": 22520},
        "wide": {"4-10": 4150, "4-9": 310, "9-10": 3240},
        "sanrenpuku": {"4-9-10": 16580},
    }

    # 3連複5頭BOX（4, 9, 10 を含む 5頭 -> 10点×100円 = 1,000円投資で 16,580円払戻）
    box_tickets = [
        BetTicket("sanrenpuku", c, 0.05, 165.8, 8.29, 100)
        for c in ["1-4-9", "1-4-10", "1-9-10", "2-4-9", "2-4-10", "2-9-10", "1-2-4", "1-2-9", "1-2-10", "4-9-10"]
    ]
    stake, ret, hit = settle_tickets_against_payouts(box_tickets, arima_payouts)
    assert stake == 1000
    assert ret == 16580
    assert hit is True

    # ワイド3点（4-9, 4-10, 9-10 各300円 -> トリプル的中）
    wide_tickets = [
        BetTicket("wide", "4-9", 0.2, 3.1, 0.62, 300),
        BetTicket("wide", "4-10", 0.1, 41.5, 4.15, 300),
        BetTicket("wide", "9-10", 0.1, 32.4, 3.24, 300),
    ]
    w_stake, w_ret, w_hit = settle_tickets_against_payouts(wide_tickets, arima_payouts)
    assert w_stake == 900
    assert w_ret == (310 + 4150 + 3240) * 3
    assert w_hit is True


def test_ev_buy_skip_decisions_across_all_bet_types() -> None:
    sim = _sample_sim_result()
    params = StrategyConfigParams(ev_threshold=1.15, budget_yen=1000, min_runners=6)

    # 単勝：馬番1に高オッズを与えれば BUY、低オッズなら SKIP
    dec_buy = build_tansho_ev_decision(sim, {"1": 10.0, "2": 2.0}, params)
    assert dec_buy.action == "BUY"
    assert dec_buy.total_stake_yen == 1000

    dec_skip = build_tansho_ev_decision(sim, {"1": 1.2, "2": 1.5}, params)
    assert dec_skip.action == "SKIP"

    # 馬連・ワイド・3連複フォーメーション・3連複5頭BOX
    dec_uma = build_pair_ev_decision(sim, "umaren", {"1-2": 30.0}, params)
    assert dec_uma.action == "BUY"

    dec_wide = build_pair_ev_decision(sim, "wide", {"1-2": 12.0}, params)
    assert dec_wide.action == "BUY"

    dec_form = build_sanrenpuku_formation_ev_decision(sim, {"1-2-4": 60.0}, params)
    assert dec_form.action == "BUY"

    dec_box = build_sanrenpuku_box5_decision(sim, {"1-2-4": 120.0}, ev_threshold=1.10, min_runners=6)
    assert dec_box.action in {"BUY", "SKIP"}


def test_ledger_drawdown_and_losing_streak_metrics() -> None:
    rids = ["R1", "R2", "R3", "R4"]
    dmap = {"R1": "2026-10-01", "R2": "2026-10-02", "R3": "2026-10-03", "R4": "2026-10-04"}
    decs = {
        rid: RaceBetDecision(
            rid,
            "tansho_ev",
            "BUY",
            None,
            [1, 2, 3, 4, 5],
            [BetTicket("tansho", "1", 0.2, 6.0, 1.2, 1000)],
            1000,
            1.2,
            0.2,
        )
        for rid in rids
    }
    # R1的中(3,000円) -> R2外れ -> R3外れ -> R4的中(2,000円)
    payouts = {
        "R1": {"tansho": {"1": 300}},
        "R2": {"tansho": {"2": 500}},
        "R3": {"tansho": {"3": 500}},
        "R4": {"tansho": {"1": 200}},
    }
    s = compute_strategy_ledger_metrics("tansho_ev", 1.2, rids, dmap, decs, payouts, initial_bankroll_yen=100_000)
    assert s.total_stake_yen == 4000
    assert s.total_return_yen == 5000
    assert s.roi_pct == pytest.approx(125.0)
    assert s.max_losing_streak == 2
    assert s.max_drawdown_yen == 2000


def test_shap_global_summary_returns_ranked_shares() -> None:
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    fcols = guard.features_by_layer("L1")[:5]
    rng = np.random.default_rng(42)
    n = 300
    df = pd.DataFrame({c: rng.normal(0, 1, n) for c in fcols})
    # 先頭特徴量に強いシグナルを持たせる
    logits = 2.0 * df[fcols[0]].to_numpy() - 0.5
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(int)

    trainer = Layer3Trainer(settings, random_seed=42)
    model = trainer._fit_single_lgbm(df.to_numpy()[:220], y[:220], df.to_numpy()[220:], y[220:])
    summary = compute_global_shap_summary(model, df, fcols)
    assert len(summary) == 5
    assert summary[0]["feature"] == fcols[0]
    assert sum(x["share_pct"] for x in summary) == pytest.approx(100.0, abs=0.5)
