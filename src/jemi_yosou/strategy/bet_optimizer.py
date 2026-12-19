"""5券種（3連複5頭BOXベースライン・単勝・馬連・ワイド・3連複フォーメーション）買い目最適化エンジン。

すべての券種で Layer 4（1,000回モンテカルロ試走）から直接得られる確率分布と
netkeibaオッズを用いて EV = P_final × Odds を算出し、閾値未満のレースは科学的に SKIP する。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import numpy as np

from jemi_yosou.simulation.monte_carlo import RaceSimulationResult
from jemi_yosou.strategy.ev_calculator import (
    BetTicket,
    RaceBetDecision,
    evaluate_sanrenpuku_box5_ev,
    format_combo,
)


@dataclass(frozen=True)
class StrategyConfigParams:
    ev_threshold: float = 1.15
    budget_yen: int = 1000
    min_runners: int = 8
    # 券種別の確率下限＆オッズ上限（極端な大穴ノイズによる誤BUY防止）
    tansho_min_prob: float = 0.08
    tansho_max_odds: float = 30.0
    umaren_min_prob: float = 0.03
    umaren_max_odds: float = 80.0
    wide_min_prob: float = 0.09
    wide_max_odds: float = 35.0
    sanrenpuku_min_prob: float = 0.015
    sanrenpuku_max_odds: float = 150.0


def select_box5_numbers(
    sim: RaceSimulationResult,
    place_probs_override: Optional[dict[int, float]] = None,
) -> list[int]:
    """3着内確率上位5頭を選出する（place_probs_override で L3単体 vs L4 MC の影響比較も対応）。"""
    if place_probs_override is not None:
        scored = [(int(hn), float(place_probs_override.get(int(hn), 0.0))) for hn in sim.horse_nums]
    else:
        scored = [(int(hn), float(p)) for hn, p in zip(sim.horse_nums, sim.final_place_probs)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return sorted([hn for hn, _ in scored[:5]])


def build_sanrenpuku_box5_decision(
    sim: RaceSimulationResult,
    sanrenpuku_odds: dict[str, float],
    ev_threshold: float,
    min_runners: int = 8,
    place_probs_override: Optional[dict[int, float]] = None,
    strategy_name: str = "sanrenpuku_box5",
) -> RaceBetDecision:
    """ベースライン戦略：3連複5頭BOX（10点×100円=1,000円固定）のBUY/SKIP判定。"""
    box5 = select_box5_numbers(sim, place_probs_override=place_probs_override)
    if len(sim.horse_nums) < min_runners:
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason=f"出走頭数不足({len(sim.horse_nums)}<{min_runners})",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=0.0,
            hit_prob=0.0,
        )

    tickets, portfolio_ev, hit_prob = evaluate_sanrenpuku_box5_ev(
        sim=sim,
        box_numbers=box5,
        sanrenpuku_odds=sanrenpuku_odds,
        unit_yen=100,
    )

    if ev_threshold <= 0.0:
        # フィルタなし全レース投資ベースライン
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="BUY",
            skip_reason=None,
            box_numbers=box5,
            tickets=tickets,
            total_stake_yen=1000,
            expected_ev=portfolio_ev,
            hit_prob=hit_prob,
        )

    if not sanrenpuku_odds or all(t.odds <= 0.0 for t in tickets):
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason="3連複オッズ未取得（前売り前／当日オッズ更新待ち）",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=0.0,
            hit_prob=hit_prob,
        )

    if portfolio_ev < ev_threshold:
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason=f"期待値不足(EV={portfolio_ev:.2f} < {ev_threshold:.2f})",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=portfolio_ev,
            hit_prob=hit_prob,
        )

    return RaceBetDecision(
        race_id=sim.race_id,
        strategy_name=strategy_name,
        action="BUY",
        skip_reason=None,
        box_numbers=box5,
        tickets=tickets,
        total_stake_yen=1000,
        expected_ev=portfolio_ev,
        hit_prob=hit_prob,
    )


def build_tansho_ev_decision(
    sim: RaceSimulationResult,
    tansho_odds: dict[str, float],
    params: StrategyConfigParams,
    max_picks: int = 2,
) -> RaceBetDecision:
    """単勝EV厳選戦略：EV >= threshold かつ確率フロアを満たす上位1〜2頭へ予算配分。"""
    box5 = select_box5_numbers(sim)
    if len(sim.horse_nums) < params.min_runners:
        return RaceBetDecision(sim.race_id, "tansho_ev", "SKIP", "頭数不足", box5, [], 0, 0.0, 0.0)

    cands: list[BetTicket] = []
    for hn, prob in zip(sim.horse_nums, sim.final_win_probs):
        combo = str(int(hn))
        odds = float(tansho_odds.get(combo, 0.0))
        if odds <= 1.0 or odds > params.tansho_max_odds or prob < params.tansho_min_prob:
            continue
        ev = float(prob) * odds
        if ev >= params.ev_threshold:
            cands.append(BetTicket("tansho", combo, float(prob), odds, ev, 0))

    if not cands:
        return RaceBetDecision(
            sim.race_id, "tansho_ev", "SKIP", f"単勝EV条件未達(>={params.ev_threshold:.2f})", box5, [], 0, 0.0, 0.0
        )

    cands.sort(key=lambda t: t.ev, reverse=True)
    picked = cands[:max_picks]
    # 予算1,000円を100円単位で均等配分（端数はEV最上位へ）
    n = len(picked)
    base_unit = (params.budget_yen // 100) // n * 100
    rem = params.budget_yen - base_unit * n
    tickets: list[BetTicket] = []
    exp_ret = 0.0
    for i, t in enumerate(picked):
        st = base_unit + (rem if i == 0 else 0)
        tickets.append(BetTicket(t.bet_type, t.combination, t.prob, t.odds, t.ev, st))
        exp_ret += st * t.ev

    total_stake = sum(t.stake_yen for t in tickets)
    hit_prob = float(sum(t.prob for t in tickets))
    return RaceBetDecision(
        race_id=sim.race_id,
        strategy_name="tansho_ev",
        action="BUY",
        skip_reason=None,
        box_numbers=box5,
        tickets=tickets,
        total_stake_yen=total_stake,
        expected_ev=exp_ret / max(total_stake, 1),
        hit_prob=min(hit_prob, 1.0),
    )


def build_pair_ev_decision(
    sim: RaceSimulationResult,
    bet_type: str,
    pair_odds: dict[str, float],
    params: StrategyConfigParams,
    max_picks: int = 3,
    top_n_pool: int = 7,
) -> RaceBetDecision:
    """馬連 / ワイド EV厳選戦略：上位候補馬ペアから EV >= threshold の買い目を最大3点厳選。"""
    box5 = select_box5_numbers(sim)
    strategy_name = f"{bet_type}_ev"
    if len(sim.horse_nums) < params.min_runners or not pair_odds:
        return RaceBetDecision(sim.race_id, strategy_name, "SKIP", "頭数不足またはオッズ未取得", box5, [], 0, 0.0, 0.0)

    min_p = params.umaren_min_prob if bet_type == "umaren" else params.wide_min_prob
    max_o = params.umaren_max_odds if bet_type == "umaren" else params.wide_max_odds

    # 3着内確率上位 top_n_pool 頭で組み合わせを評価
    order = np.argsort(-sim.final_place_probs)[:top_n_pool]
    pool_nums = sorted([int(sim.horse_nums[i]) for i in order])

    cands: list[BetTicket] = []
    for a, b in combinations(pool_nums, 2):
        combo = format_combo((a, b))
        odds = float(pair_odds.get(combo, 0.0))
        if odds <= 1.0 or odds > max_o:
            continue
        prob = sim.estimate_combo_prob(bet_type, (a, b))
        if prob < min_p:
            continue
        ev = prob * odds
        if ev >= params.ev_threshold:
            cands.append(BetTicket(bet_type, combo, prob, odds, ev, 0))

    if not cands:
        return RaceBetDecision(
            sim.race_id, strategy_name, "SKIP", f"{bet_type} EV未達(>={params.ev_threshold:.2f})", box5, [], 0, 0.0, 0.0
        )

    cands.sort(key=lambda t: t.ev, reverse=True)
    picked = cands[:max_picks]
    n = len(picked)
    # 1点あたり均等（最大budget_yen、端数切り捨て100円単位）
    unit = max(100, (params.budget_yen // 100 // n) * 100)
    tickets = [BetTicket(t.bet_type, t.combination, t.prob, t.odds, t.ev, unit) for t in picked]
    total_stake = sum(t.stake_yen for t in tickets)
    exp_ret = sum(t.stake_yen * t.ev for t in tickets)

    # 少なくとも1点的中する確率をMC試走から直接計算
    idx_map = {int(hn): i for i, hn in enumerate(sim.horse_nums)}
    hit_mask = np.zeros(sim.ranks_matrix.shape[0], dtype=bool)
    k_rank = 2 if bet_type == "umaren" else 3
    for t in tickets:
        p1, p2 = (int(x) for x in t.combination.split("-"))
        hit_mask |= (sim.ranks_matrix[:, idx_map[p1]] <= k_rank) & (sim.ranks_matrix[:, idx_map[p2]] <= k_rank)

    return RaceBetDecision(
        race_id=sim.race_id,
        strategy_name=strategy_name,
        action="BUY",
        skip_reason=None,
        box_numbers=box5,
        tickets=tickets,
        total_stake_yen=total_stake,
        expected_ev=exp_ret / max(total_stake, 1),
        hit_prob=float(np.mean(hit_mask)),
    )


def build_sanrenpuku_formation_ev_decision(
    sim: RaceSimulationResult,
    sanrenpuku_odds: dict[str, float],
    params: StrategyConfigParams,
    max_tickets: int = 10,
) -> RaceBetDecision:
    """3連複フォーメーションEV最適化：軸候補（3着内確率上位2頭）× 相手上位7頭からEV>=thresholdのみ厳選。"""
    box5 = select_box5_numbers(sim)
    strategy_name = "sanrenpuku_formation_ev"
    if len(sim.horse_nums) < params.min_runners or not sanrenpuku_odds:
        return RaceBetDecision(sim.race_id, strategy_name, "SKIP", "頭数不足またはオッズ未取得", box5, [], 0, 0.0, 0.0)

    order = np.argsort(-sim.final_place_probs)
    axis_set = {int(sim.horse_nums[i]) for i in order[:2]}
    pool_nums = sorted([int(sim.horse_nums[i]) for i in order[:7]])

    cands: list[BetTicket] = []
    for tri in combinations(pool_nums, 3):
        if not (axis_set & set(tri)):
            continue
        combo = format_combo(tri)
        odds = float(sanrenpuku_odds.get(combo, 0.0))
        if odds <= 1.0 or odds > params.sanrenpuku_max_odds:
            continue
        prob = sim.estimate_combo_prob("sanrenpuku", tri)
        if prob < params.sanrenpuku_min_prob:
            continue
        ev = prob * odds
        if ev >= params.ev_threshold:
            cands.append(BetTicket("sanrenpuku", combo, prob, odds, ev, 100))

    if not cands:
        return RaceBetDecision(
            sim.race_id, strategy_name, "SKIP", f"3連複F EV未達(>={params.ev_threshold:.2f})", box5, [], 0, 0.0, 0.0
        )

    cands.sort(key=lambda t: t.ev, reverse=True)
    tickets = cands[:max_tickets]
    total_stake = sum(t.stake_yen for t in tickets)
    exp_ret = sum(t.stake_yen * t.ev for t in tickets)

    idx_map = {int(hn): i for i, hn in enumerate(sim.horse_nums)}
    hit_mask = np.zeros(sim.ranks_matrix.shape[0], dtype=bool)
    for t in tickets:
        h1, h2, h3 = (int(x) for x in t.combination.split("-"))
        hit_mask |= (
            (sim.ranks_matrix[:, idx_map[h1]] <= 3)
            & (sim.ranks_matrix[:, idx_map[h2]] <= 3)
            & (sim.ranks_matrix[:, idx_map[h3]] <= 3)
        )

    return RaceBetDecision(
        race_id=sim.race_id,
        strategy_name=strategy_name,
        action="BUY",
        skip_reason=None,
        box_numbers=box5,
        tickets=tickets,
        total_stake_yen=total_stake,
        expected_ev=exp_ret / max(total_stake, 1),
        hit_prob=float(np.mean(hit_mask)),
    )


def select_wide_nagashi3_axis_and_partners(
    sim: RaceSimulationResult,
    place_probs_override: Optional[dict[int, float]] = None,
) -> tuple[Optional[int], list[int]]:
    """L4最終複勝率（または指定複勝率）上位4頭から、軸◎（1位）と相手○▲△（2〜4位）を返す。"""
    if place_probs_override is not None:
        scored = [(int(hn), float(place_probs_override.get(int(hn), 0.0))) for hn in sim.horse_nums]
    else:
        scored = [(int(hn), float(p)) for hn, p in zip(sim.horse_nums, sim.final_place_probs)]
    scored.sort(key=lambda x: (-x[1], x[0]))
    if len(scored) < 4:
        return None, []
    axis = scored[0][0]
    partners = [hn for hn, _ in scored[1:4]]
    return axis, partners


def evaluate_wide_nagashi3_tickets(
    sim: RaceSimulationResult,
    wide_odds: dict[str, float],
    unit_yen: int = 300,
    place_probs_override: Optional[dict[int, float]] = None,
) -> tuple[Optional[int], list[int], list[BetTicket], float, float]:
    """ワイド ◎軸流し3点（◎→○▲△、各unit_yen円）の全3点チケット・ポートフォリオEV・MC的中率を算出する。"""
    axis, partners = select_wide_nagashi3_axis_and_partners(sim, place_probs_override=place_probs_override)
    if axis is None or len(partners) != 3:
        return None, [], [], 0.0, 0.0

    tickets: list[BetTicket] = []
    exp_ret = 0.0
    total_stake = 0
    for partner in partners:
        combo = format_combo((axis, partner))
        prob = sim.estimate_combo_prob("wide", (axis, partner))
        odds = float(wide_odds.get(combo, 0.0))
        ev = prob * odds
        tickets.append(BetTicket("wide", combo, prob, odds, ev, unit_yen))
        exp_ret += unit_yen * ev
        total_stake += unit_yen

    portfolio_ev = exp_ret / max(total_stake, 1)

    idx_map = {int(hn): i for i, hn in enumerate(sim.horse_nums)}
    axis_in3 = sim.ranks_matrix[:, idx_map[axis]] <= 3
    any_partner_in3 = np.zeros(sim.ranks_matrix.shape[0], dtype=bool)
    for partner in partners:
        any_partner_in3 |= sim.ranks_matrix[:, idx_map[partner]] <= 3
    hit_prob = float(np.mean(axis_in3 & any_partner_in3))

    return axis, partners, tickets, portfolio_ev, hit_prob


def build_wide_nagashi3_decision(
    sim: RaceSimulationResult,
    wide_odds: dict[str, float],
    ev_threshold: float = 1.20,
    unit_yen: int = 300,
    min_runners: int = 8,
    place_probs_override: Optional[dict[int, float]] = None,
    strategy_name: str = "wide_nagashi3_ev",
) -> RaceBetDecision:
    """標準メイン買い目①：ワイド ◎軸流し3点（300円×3点＝900円固定・ポートフォリオEV≧1.20）のBUY/SKIP判定。"""
    box5 = select_box5_numbers(sim, place_probs_override=place_probs_override)
    if len(sim.horse_nums) < min_runners:
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason=f"出走頭数不足({len(sim.horse_nums)}<{min_runners})",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=0.0,
            hit_prob=0.0,
        )

    axis, partners, tickets, portfolio_ev, hit_prob = evaluate_wide_nagashi3_tickets(
        sim=sim,
        wide_odds=wide_odds,
        unit_yen=unit_yen,
        place_probs_override=place_probs_override,
    )
    if axis is None or len(tickets) != 3:
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason="ワイド◎軸流し3点の対象馬不足",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=0.0,
            hit_prob=0.0,
        )

    total_stake = sum(t.stake_yen for t in tickets)
    if ev_threshold <= 0.0:
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="BUY",
            skip_reason=None,
            box_numbers=box5,
            tickets=tickets,
            total_stake_yen=total_stake,
            expected_ev=portfolio_ev,
            hit_prob=hit_prob,
        )

    if not wide_odds or all(t.odds <= 0.0 for t in tickets):
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason="ワイドオッズ未取得（前売り前／当日オッズ更新待ち）",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=0.0,
            hit_prob=hit_prob,
        )

    if portfolio_ev < ev_threshold:
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason=f"ワイド◎軸流し3点 期待値不足(EV={portfolio_ev:.2f} < {ev_threshold:.2f})",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=portfolio_ev,
            hit_prob=hit_prob,
        )

    return RaceBetDecision(
        race_id=sim.race_id,
        strategy_name=strategy_name,
        action="BUY",
        skip_reason=None,
        box_numbers=box5,
        tickets=tickets,
        total_stake_yen=total_stake,
        expected_ev=portfolio_ev,
        hit_prob=hit_prob,
    )
