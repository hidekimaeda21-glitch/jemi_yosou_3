"""5券種（3連複5頭BOXベースライン・単勝・馬連・ワイド・3連複フォーメーション）買い目最適化エンジン。

すべての券種で Layer 4（1,000回モンテカルロ試走）から直接得られる確率分布と
netkeibaオッズを用いて EV = P_final × Odds を算出し、閾値未満のレースは科学的に SKIP する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import numpy as np

from jemi_yosou.simulation.monte_carlo import RaceSimulationResult
from jemi_yosou.strategy.ev_calculator import (
    DEFAULT_EV_SHRINKAGE,
    BetTicket,
    EvShrinkageConfig,
    RaceBetDecision,
    compute_shrunk_ticket_ev,
    evaluate_sanrenpuku_box5_ev,
    evaluate_sanrenpuku_form12_ev,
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
    wide_max_odds: float = 30.0
    sanrenpuku_min_prob: float = 0.015
    sanrenpuku_max_odds: float = 150.0
    shrinkage: EvShrinkageConfig = DEFAULT_EV_SHRINKAGE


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
    shrinkage: Optional[EvShrinkageConfig] = None,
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
        shrinkage=shrinkage,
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

    if any(t.odds <= 0.0 for t in tickets):
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason="3連複オッズ一部未取得／取消馬含む（全10点オッズ待ち）",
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


def select_sanrenpuku_form12_groups(
    sim: RaceSimulationResult,
    place_probs_override: Optional[dict[int, float]] = None,
) -> tuple[list[int], list[int], list[int]]:
    """3着内確率上位7頭から、3連複7頭12点フォーメーション（1位 / 2〜4位 / 2〜7位）を返す。"""
    if place_probs_override is not None:
        scored = [(int(hn), float(place_probs_override.get(int(hn), 0.0))) for hn in sim.horse_nums]
    else:
        scored = [(int(hn), float(p)) for hn, p in zip(sim.horse_nums, sim.final_place_probs)]
    scored.sort(key=lambda x: (-x[1], x[0]))
    if len(scored) < 7:
        return [], [], []
    top7 = [hn for hn, _ in scored[:7]]
    return [top7[0]], top7[1:4], top7[1:7]


def build_sanrenpuku_form12_decision(
    sim: RaceSimulationResult,
    sanrenpuku_odds: dict[str, float],
    ev_threshold: float,
    min_runners: int = 8,
    place_probs_override: Optional[dict[int, float]] = None,
    strategy_name: str = "sanrenpuku_form12",
    shrinkage: Optional[EvShrinkageConfig] = None,
) -> RaceBetDecision:
    """新方式：3連複7頭12点フォーメーション（1頭目1位 / 2頭目2〜4位 / 3頭目2〜7位＝1,200円）のBUY/SKIP判定。"""
    col1, col2, col3 = select_sanrenpuku_form12_groups(sim, place_probs_override=place_probs_override)
    top7 = col1 + col3
    eff_min_runners = max(int(min_runners), 7)
    if len(sim.horse_nums) < eff_min_runners or not col1:
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason=f"出走頭数不足({len(sim.horse_nums)}<{eff_min_runners})",
            box_numbers=top7,
            tickets=[],
            total_stake_yen=0,
            expected_ev=0.0,
            hit_prob=0.0,
        )

    tickets, portfolio_ev, hit_prob = evaluate_sanrenpuku_form12_ev(
        sim=sim,
        col1=col1,
        col2=col2,
        col3=col3,
        sanrenpuku_odds=sanrenpuku_odds,
        unit_yen=100,
        shrinkage=shrinkage,
    )
    total_cost = len(tickets) * 100

    if ev_threshold <= 0.0:
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="BUY",
            skip_reason=None,
            box_numbers=top7,
            tickets=tickets,
            total_stake_yen=total_cost,
            expected_ev=portfolio_ev,
            hit_prob=hit_prob,
        )

    if not sanrenpuku_odds or all(t.odds <= 0.0 for t in tickets):
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason="3連複オッズ未取得（前売り前／当日オッズ更新待ち）",
            box_numbers=top7,
            tickets=[],
            total_stake_yen=0,
            expected_ev=0.0,
            hit_prob=hit_prob,
        )

    if any(t.odds <= 0.0 for t in tickets):
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason="3連複オッズ一部未取得／取消馬含む（全12点オッズ待ち）",
            box_numbers=top7,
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
            box_numbers=top7,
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
        box_numbers=top7,
        tickets=tickets,
        total_stake_yen=total_cost,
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

    n_trials = int(sim.ranks_matrix.shape[0])
    cands: list[BetTicket] = []
    for hn, prob in zip(sim.horse_nums, sim.final_win_probs):
        combo = str(int(hn))
        odds = float(tansho_odds.get(combo, 0.0))
        if odds <= 1.0 or odds > params.tansho_max_odds or prob < params.tansho_min_prob:
            continue
        _, ev = compute_shrunk_ticket_ev(float(prob), n_trials, odds, "tansho", params.shrinkage)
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
    n_trials = int(sim.ranks_matrix.shape[0])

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
        _, ev = compute_shrunk_ticket_ev(float(prob), n_trials, odds, bet_type, params.shrinkage)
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
    n_trials = int(sim.ranks_matrix.shape[0])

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
        _, ev = compute_shrunk_ticket_ev(float(prob), n_trials, odds, "sanrenpuku", params.shrinkage)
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


def _allocate_non_torigami_stakes(
    tickets: list[BetTicket],
    total_budget_yen: int,
    min_unit_yen: int = 100,
) -> Optional[list[int]]:
    """各票の単体的中で total_budget_yen 以上を回収できる100円単位の配分を求める。"""
    if not tickets or any(t.odds <= 1.0 for t in tickets):
        return None
    req = [max(min_unit_yen, int(math.ceil(total_budget_yen / t.odds / 100.0) * 100)) for t in tickets]
    if sum(req) > total_budget_yen:
        return None
    stakes = list(req)
    rem = total_budget_yen - sum(req)
    while rem >= 100:
        best_idx = max(range(len(tickets)), key=lambda i: (tickets[i].ev, -stakes[i]))
        stakes[best_idx] += 100
        rem -= 100
    return stakes


def _allocate_ev_kelly_stakes(
    tickets: list[BetTicket],
    total_budget_yen: int,
    min_unit_yen: int = 100,
    max_ticket_yen: int = 600,
    avoid_torigami: bool = True,
) -> Optional[list[int]]:
    """トリガミ回避制約＋上限付きハーフ・ケリー（EV傾斜）配分を100円単位で算出する。"""
    if not tickets or any(t.odds <= 1.0 for t in tickets):
        return None
    if total_budget_yen < len(tickets) * min_unit_yen:
        return None

    n = len(tickets)
    if avoid_torigami:
        req = [max(min_unit_yen, int(math.ceil(total_budget_yen / t.odds / 100.0) * 100)) for t in tickets]
        if sum(req) > total_budget_yen or any(r > max_ticket_yen for r in req):
            return None
    else:
        req = [min_unit_yen] * n
        if any(r > max_ticket_yen for r in req):
            return None

    # ハーフ・ケリー重み f_i = 0.5 * max((EV_i - 1) / (Odds_i - 1), 0.02)
    kelly_weights = [
        0.5 * max((float(t.ev) - 1.0) / max(float(t.odds) - 1.0, 0.2), 0.02)
        for t in tickets
    ]
    w_sum = sum(kelly_weights)
    if w_sum <= 0.0:
        kelly_weights = [1.0] * n
        w_sum = float(n)

    stakes = list(req)
    rem = total_budget_yen - sum(req)
    if rem <= 0:
        return stakes

    target = [total_budget_yen * (w / w_sum) for w in kelly_weights]
    while rem >= 100:
        candidates = [i for i in range(n) if stakes[i] + 100 <= max_ticket_yen]
        if not candidates:
            break
        best_idx = max(
            candidates,
            key=lambda i: (target[i] - stakes[i], kelly_weights[i], float(tickets[i].ev), -stakes[i]),
        )
        stakes[best_idx] += 100
        rem -= 100

    # 上限キャップにより残余がある場合（極小予算整合時）は上限を満たす範囲の最大値で確定
    return stakes


def _wide_nagashi3_budget_and_cap(n_tickets: int, tickets: list[BetTicket], unit_yen: int) -> tuple[int, int]:
    """死に票カット後の残票数に応じた上限付き総予算・1票上限を返す。"""
    if n_tickets >= 3:
        return unit_yen * 3, max(500, unit_yen)
    if n_tickets == 2:
        return unit_yen * 2, max(400, unit_yen)
    top_ev = float(tickets[0].ev) if tickets else 0.0
    budget_1 = unit_yen + (100 if top_ev >= 1.35 else 0)
    return min(budget_1, 500), 500


def apply_wide_nagashi3_torigami_guard(
    tickets: list[BetTicket],
    total_budget_yen: int = 900,
    min_unit_yen: int = 100,
    max_ticket_yen: int = 500,
    use_kelly_tilt: bool = False,
) -> tuple[list[BetTicket], bool, Optional[str]]:
    """ワイド◎軸流しのトリガミ防止ガード（傾斜配分 -> 低オッズ票除外＆再配分）。"""
    if not tickets or any(t.odds <= 0.0 for t in tickets):
        return tickets, False, None

    if use_kelly_tilt:
        kelly_stakes = _allocate_ev_kelly_stakes(
            tickets,
            total_budget_yen,
            min_unit_yen=min_unit_yen,
            max_ticket_yen=max_ticket_yen,
            avoid_torigami=True,
        )
        if kelly_stakes is not None:
            adjusted = [
                BetTicket(t.bet_type, t.combination, t.prob, t.odds, t.ev, stake)
                for t, stake in zip(tickets, kelly_stakes)
            ]
            changed = any(t.stake_yen != a.stake_yen for t, a in zip(tickets, adjusted))
            return adjusted, changed, "ハーフケリーEV傾斜配分（トリガミ回避）"

        # 予算・上限内でトリガミ回避不能なら低オッズ票から除外して残票へ再配分（3→2→1票）
        by_odds_desc = sorted(tickets, key=lambda t: t.odds, reverse=True)
        for keep_k in range(len(by_odds_desc) - 1, 0, -1):
            kept_set = {t.combination for t in by_odds_desc[:keep_k]}
            ordered_kept = [t for t in tickets if t.combination in kept_set]
            # 1票残す場合は予算を再計算（高EVなら+100円）
            k_budget, k_cap = _wide_nagashi3_budget_and_cap(
                len(ordered_kept),
                ordered_kept,
                max(min_unit_yen, total_budget_yen // max(len(tickets), 1)),
            )
            stakes_k = _allocate_ev_kelly_stakes(
                ordered_kept,
                min(k_budget, total_budget_yen),
                min_unit_yen=min_unit_yen,
                max_ticket_yen=max(k_cap, max_ticket_yen),
                avoid_torigami=True,
            )
            if stakes_k is not None:
                adjusted = [
                    BetTicket(t.bet_type, t.combination, t.prob, t.odds, t.ev, stake)
                    for t, stake in zip(ordered_kept, stakes_k)
                ]
                return adjusted, True, "トリガミ回避除外＆ハーフケリー配分"
        return [], True, "トリガミ回避不能（全票低オッズ）"

    # 均等配分で全票が投資総額以上を回収できるなら無変更
    if all(t.odds * t.stake_yen >= total_budget_yen - 1e-9 for t in tickets):
        return tickets, False, None

    # 1) 3票を維持したまま傾斜配分でトリガミ回避を試みる
    tilted = _allocate_non_torigami_stakes(tickets, total_budget_yen, min_unit_yen=min_unit_yen)
    if tilted is not None:
        adjusted = [
            BetTicket(t.bet_type, t.combination, t.prob, t.odds, t.ev, stake) for t, stake in zip(tickets, tilted)
        ]
        return adjusted, True, "トリガミ回避傾斜配分"

    # 2) 予算内で3票カバー不能なら低オッズ票から除外して残票へ再配分（2票→1票）
    by_odds_desc = sorted(tickets, key=lambda t: t.odds, reverse=True)
    for keep_k in range(len(by_odds_desc) - 1, 0, -1):
        kept = by_odds_desc[:keep_k]
        # 元の相手順序を維持
        kept_set = {t.combination for t in kept}
        ordered_kept = [t for t in tickets if t.combination in kept_set]
        stakes_k = _allocate_non_torigami_stakes(ordered_kept, total_budget_yen, min_unit_yen=min_unit_yen)
        if stakes_k is not None:
            adjusted = [
                BetTicket(t.bet_type, t.combination, t.prob, t.odds, t.ev, stake)
                for t, stake in zip(ordered_kept, stakes_k)
            ]
            return adjusted, True, "トリガミ回避除外＆傾斜配分"

    return [], True, "トリガミ回避不能（全票低オッズ）"


def evaluate_wide_nagashi3_tickets(
    sim: RaceSimulationResult,
    wide_odds: dict[str, float],
    unit_yen: int = 300,
    place_probs_override: Optional[dict[int, float]] = None,
    shrinkage: Optional[EvShrinkageConfig] = None,
    avoid_torigami: bool = True,
    min_ticket_ev: Optional[float] = 1.10,
    use_kelly_tilt: bool = True,
) -> tuple[Optional[int], list[int], list[BetTicket], float, float]:
    """ワイド ◎軸流し（最大3点・個別票EV死に票カット・上限付きハーフケリー傾斜配分）を評価する。"""
    axis, partners = select_wide_nagashi3_axis_and_partners(sim, place_probs_override=place_probs_override)
    if axis is None or len(partners) != 3:
        return None, [], [], 0.0, 0.0

    cfg = shrinkage if shrinkage is not None else DEFAULT_EV_SHRINKAGE
    n_trials = int(sim.ranks_matrix.shape[0])
    raw_tickets: list[BetTicket] = []
    partner_by_combo: dict[str, int] = {}
    for partner in partners:
        combo = format_combo((axis, partner))
        prob = sim.estimate_combo_prob("wide", (axis, partner))
        odds = float(wide_odds.get(combo, 0.0))
        _, ev = compute_shrunk_ticket_ev(prob, n_trials, odds, "wide", cfg)
        raw_tickets.append(BetTicket("wide", combo, prob, odds, ev, unit_yen))
        partner_by_combo[combo] = partner

    # 一部でもオッズ欠損がある場合は死に票カット・トリガミガードを適用せず元3票を返し欠損SKIP判定へ委ねる
    has_missing_odds = any(t.odds <= 0.0 for t in raw_tickets)
    if has_missing_odds:
        final_tickets = raw_tickets
    else:
        working_tickets = raw_tickets
        if min_ticket_ev is not None and min_ticket_ev > 0.0:
            working_tickets = [t for t in raw_tickets if float(t.ev) >= float(min_ticket_ev)]
            if not working_tickets:
                return axis, [], [], 0.0, 0.0

        eff_budget, max_cap = _wide_nagashi3_budget_and_cap(len(working_tickets), working_tickets, unit_yen)
        if avoid_torigami:
            final_tickets, _, _ = apply_wide_nagashi3_torigami_guard(
                working_tickets,
                total_budget_yen=eff_budget,
                min_unit_yen=100,
                max_ticket_yen=max_cap,
                use_kelly_tilt=use_kelly_tilt,
            )
        elif use_kelly_tilt:
            k_stakes = _allocate_ev_kelly_stakes(
                working_tickets,
                eff_budget,
                min_unit_yen=100,
                max_ticket_yen=max_cap,
                avoid_torigami=False,
            )
            if k_stakes is not None:
                final_tickets = [
                    BetTicket(t.bet_type, t.combination, t.prob, t.odds, t.ev, s)
                    for t, s in zip(working_tickets, k_stakes)
                ]
            else:
                final_tickets = working_tickets
        else:
            final_tickets = working_tickets

    active_partners = [partner_by_combo[t.combination] for t in final_tickets if t.combination in partner_by_combo]
    total_stake = sum(t.stake_yen for t in final_tickets)
    exp_ret = sum(t.stake_yen * t.ev for t in final_tickets)
    portfolio_ev = exp_ret / max(total_stake, 1) if final_tickets else 0.0

    if not active_partners:
        return axis, [], [], 0.0, 0.0

    idx_map = {int(hn): i for i, hn in enumerate(sim.horse_nums)}
    axis_in3 = sim.ranks_matrix[:, idx_map[axis]] <= 3
    any_partner_in3 = np.zeros(sim.ranks_matrix.shape[0], dtype=bool)
    for partner in active_partners:
        any_partner_in3 |= sim.ranks_matrix[:, idx_map[partner]] <= 3
    hit_prob = float(np.mean(axis_in3 & any_partner_in3))

    return axis, active_partners, final_tickets, portfolio_ev, hit_prob


def build_wide_nagashi3_decision(
    sim: RaceSimulationResult,
    wide_odds: dict[str, float],
    ev_threshold: float = 1.20,
    unit_yen: int = 300,
    min_runners: int = 8,
    place_probs_override: Optional[dict[int, float]] = None,
    strategy_name: str = "wide_nagashi3_ev",
    shrinkage: Optional[EvShrinkageConfig] = None,
    avoid_torigami: bool = True,
    min_ticket_ev: float = 1.10,
    use_kelly_tilt: bool = True,
) -> RaceBetDecision:
    """標準補助枠：ワイド ◎軸流し（死に票カット1〜3点可変・上限付きハーフケリー配分）のBUY/SKIP判定。"""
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

    # Stage A: まず死に票カット前の元3点候補を取得し、オッズ欠損とレース単位EVゲートを厳格判定
    axis_raw, _, raw_tickets, raw_portfolio_ev, raw_hit_prob = evaluate_wide_nagashi3_tickets(
        sim=sim,
        wide_odds=wide_odds,
        unit_yen=unit_yen,
        place_probs_override=place_probs_override,
        shrinkage=shrinkage,
        avoid_torigami=False,
        min_ticket_ev=None,
        use_kelly_tilt=False,
    )
    if axis_raw is None:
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

    if ev_threshold <= 0.0:
        _, _, base_tickets, base_ev, base_hit_prob = evaluate_wide_nagashi3_tickets(
            sim=sim,
            wide_odds=wide_odds,
            unit_yen=unit_yen,
            place_probs_override=place_probs_override,
            shrinkage=shrinkage,
            avoid_torigami=avoid_torigami,
            min_ticket_ev=None,
            use_kelly_tilt=False,
        )
        if not base_tickets:
            return RaceBetDecision(
                race_id=sim.race_id,
                strategy_name=strategy_name,
                action="SKIP",
                skip_reason="トリガミ回避不能（全票低オッズのため見送り）",
                box_numbers=box5,
                tickets=[],
                total_stake_yen=0,
                expected_ev=0.0,
                hit_prob=0.0,
            )
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="BUY",
            skip_reason=None,
            box_numbers=box5,
            tickets=base_tickets,
            total_stake_yen=sum(t.stake_yen for t in base_tickets),
            expected_ev=base_ev,
            hit_prob=base_hit_prob,
        )

    if not wide_odds or (raw_tickets and all(t.odds <= 0.0 for t in raw_tickets)):
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason="ワイドオッズ未取得（前売り前／当日オッズ更新待ち）",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=0.0,
            hit_prob=raw_hit_prob,
        )

    if raw_tickets and any(t.odds <= 0.0 for t in raw_tickets):
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason="ワイドオッズ一部未取得／取消馬含む（全3点オッズ待ち）",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=0.0,
            hit_prob=raw_hit_prob,
        )

    # レース選別ゲート：元3点平均EVが基準未満なら即SKIP（単発穴ワイドの過剰通過を防止）
    if raw_portfolio_ev < ev_threshold:
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason=f"ワイド◎軸流し 期待値不足(3点平均EV={raw_portfolio_ev:.2f} < {ev_threshold:.2f})",
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=raw_portfolio_ev,
            hit_prob=raw_hit_prob,
        )

    # Stage B: レース選別通過後のみ、死に票カット（個別票EV < min_ticket_ev）＋上限付きハーフケリー配分を適用
    _, _, tickets, portfolio_ev, hit_prob = evaluate_wide_nagashi3_tickets(
        sim=sim,
        wide_odds=wide_odds,
        unit_yen=unit_yen,
        place_probs_override=place_probs_override,
        shrinkage=shrinkage,
        avoid_torigami=avoid_torigami,
        min_ticket_ev=min_ticket_ev,
        use_kelly_tilt=use_kelly_tilt,
    )
    if not tickets:
        skip_msg = (
            f"ワイド◎軸流し 死に票カット後対象なし（全票 EV < {min_ticket_ev:.2f}）"
            if (min_ticket_ev is not None and min_ticket_ev > 0.0)
            else "トリガミ回避不能（全票低オッズのため見送り）"
        )
        return RaceBetDecision(
            race_id=sim.race_id,
            strategy_name=strategy_name,
            action="SKIP",
            skip_reason=skip_msg,
            box_numbers=box5,
            tickets=[],
            total_stake_yen=0,
            expected_ev=raw_portfolio_ev,
            hit_prob=0.0,
        )

    total_stake = sum(t.stake_yen for t in tickets)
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
