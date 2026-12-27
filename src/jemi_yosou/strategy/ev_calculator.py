"""期待値（EV = 予測確率 × netkeibaオッズ）算出＆科学的 BUY / SKIP 判定エンジン。

プロ実務上のノイズ防御：
- 1,000回モンテカルロ試走では、極端な大穴馬（単勝200倍等）がたまたま2回勝つだけで
  `0.002 × 200 = 0.40`〜過大分散により誤った高EVが生じ得る。
- そのため、最小的中確率フロア（`min_prob`）およびオッズ信頼上限（`max_odds`）を券種別に設け、
  統計的に信頼できる期待値エッジのみを `BUY` 対象として厳選する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Optional

from jemi_yosou.simulation.monte_carlo import RaceSimulationResult

# JRA公式払戻率（控除後還元率）：EV_ONLY層の市場インプライド確率逆算用
JRA_TAKEOUT_RATES: dict[str, float] = {
    "tansho": 0.80,
    "fukusho": 0.80,
    "umaren": 0.775,
    "wide": 0.775,
    "sanrenpuku": 0.75,
}


@dataclass(frozen=True)
class EvShrinkageConfig:
    """EV_ONLY層の「勝者の呪い」除去パラメータ（直交設計を維持しL1〜L4には一切非干渉）。"""

    ai_weight: float = 0.65  # Benter(1994)準拠の対数線形オピニオンプール重み α
    lcb_z: float = 1.0  # Wilson 1-sigma 保守的下側信頼限界
    tansho_max_odds: float = 30.0
    tansho_min_prob: float = 0.03
    umaren_max_odds: float = 80.0
    umaren_min_prob: float = 0.008
    wide_max_odds: float = 30.0
    wide_min_prob: float = 0.02
    sanrenpuku_max_odds: float = 150.0
    sanrenpuku_min_prob: float = 0.002
    use_shrinkage: bool = True

    def limits_for(self, bet_type: str) -> tuple[float, float]:
        if bet_type == "tansho":
            return self.tansho_max_odds, self.tansho_min_prob
        if bet_type == "umaren":
            return self.umaren_max_odds, self.umaren_min_prob
        if bet_type == "wide":
            return self.wide_max_odds, self.wide_min_prob
        if bet_type == "sanrenpuku":
            return self.sanrenpuku_max_odds, self.sanrenpuku_min_prob
        return 100.0, 0.005

    def to_dict(self) -> dict[str, Any]:
        return {
            "use_shrinkage": self.use_shrinkage,
            "ai_weight": self.ai_weight,
            "lcb_z": self.lcb_z,
            "tansho_max_odds": self.tansho_max_odds,
            "tansho_min_prob": self.tansho_min_prob,
            "umaren_max_odds": self.umaren_max_odds,
            "umaren_min_prob": self.umaren_min_prob,
            "wide_max_odds": self.wide_max_odds,
            "wide_min_prob": self.wide_min_prob,
            "sanrenpuku_max_odds": self.sanrenpuku_max_odds,
            "sanrenpuku_min_prob": self.sanrenpuku_min_prob,
        }


DEFAULT_EV_SHRINKAGE = EvShrinkageConfig()


def wilson_lower_bound(prob: float, n_trials: int, z: float = 1.0) -> float:
    """MC試走比率に対するWilsonスコア保守的下側信頼限界を返す。"""
    p = float(prob)
    if n_trials <= 0 or p <= 0.0:
        return 0.0
    p = min(p, 1.0)
    if z <= 0.0:
        return p
    n = float(n_trials)
    z2 = float(z * z)
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt(max((p * (1.0 - p) + z2 / (4.0 * n)) / n, 0.0))
    return max(0.0, (center - margin) / denom)


def compute_shrunk_ticket_ev(
    prob_mc: float,
    n_trials: int,
    raw_odds: float,
    bet_type: str,
    config: EvShrinkageConfig = DEFAULT_EV_SHRINKAGE,
) -> tuple[float, float]:
    """EV_ONLY層でWilson下側信頼限界・対数線形プール収縮・オッズ上限クリップを適用した(収縮確率, 保守的EV)を返す。

    注意：市場インプライド確率はクリップ前の実オッズ `raw_odds` から算出する
    （クリップ後オッズでの市場確率過大評価を防止）。
    """
    odds = float(raw_odds)
    p_mc = float(prob_mc)
    if odds <= 1.0 or p_mc <= 0.0:
        return 0.0, 0.0

    if not config.use_shrinkage:
        return p_mc, p_mc * odds

    max_odds, min_prob = config.limits_for(bet_type)
    if p_mc < min_prob:
        return 0.0, 0.0

    p_ai = wilson_lower_bound(p_mc, n_trials, z=config.lcb_z)
    if p_ai <= 0.0:
        return 0.0, 0.0

    takeout = JRA_TAKEOUT_RATES.get(bet_type, 0.75)
    p_mkt = min(max(takeout / odds, 1e-6), 0.95)
    alpha = min(max(config.ai_weight, 0.0), 1.0)
    p_pool = (p_ai**alpha) * (p_mkt ** (1.0 - alpha))
    eff_odds = min(odds, max_odds)
    return float(p_pool), float(p_pool * eff_odds)


@dataclass(frozen=True)
class BetTicket:
    bet_type: str  # tansho / umaren / wide / sanrenpuku
    combination: str  # 正規化済み組番 ("7", "4-10", "4-9-10")
    prob: float  # Layer 4 MC試走から直接算出した的中確率
    odds: float  # netkeiba オッズ（ワイドは保守的に下限オッズ）
    ev: float  # EV_ONLY層で算出した保守的期待値（収縮・上限クリップ適用済み）
    stake_yen: int  # 投資額（100円単位）

    def to_dict(self) -> dict[str, Any]:
        return {
            "bet_type": self.bet_type,
            "combination": self.combination,
            "prob": round(self.prob, 5),
            "odds": round(self.odds, 2),
            "ev": round(self.ev, 4),
            "stake_yen": int(self.stake_yen),
        }


@dataclass(frozen=True)
class RaceBetDecision:
    race_id: str
    strategy_name: str
    action: str  # "BUY" or "SKIP"
    skip_reason: Optional[str]
    box_numbers: list[int]
    tickets: list[BetTicket]
    total_stake_yen: int
    expected_ev: float  # 投資ポートフォリオ全体の加重期待回収率
    hit_prob: float  # 少なくとも1点的中する確率（MC試走ベース）


def format_combo(nums: tuple[int, ...] | list[int]) -> str:
    return "-".join(str(n) for n in sorted(int(x) for x in nums))


def evaluate_sanrenpuku_box5_ev(
    sim: RaceSimulationResult,
    box_numbers: list[int],
    sanrenpuku_odds: dict[str, float],
    unit_yen: int = 100,
    shrinkage: Optional[EvShrinkageConfig] = None,
) -> tuple[list[BetTicket], float, float]:
    """3連複5頭BOX（10点 × 100円 = 1,000円固定）の全10点について保守的EV（収縮＋上限クリップ）を算出する。"""
    sorted_box = sorted(int(x) for x in box_numbers)
    if len(sorted_box) < 3:
        return [], 0.0, 0.0

    cfg = shrinkage if shrinkage is not None else DEFAULT_EV_SHRINKAGE
    n_trials = int(sim.ranks_matrix.shape[0])
    tickets: list[BetTicket] = []
    expected_return_yen = 0.0
    total_stake = 0

    for tri in combinations(sorted_box, 3):
        combo_key = format_combo(tri)
        prob = sim.estimate_combo_prob("sanrenpuku", tri)
        odds = float(sanrenpuku_odds.get(combo_key, 0.0))
        _, ev = compute_shrunk_ticket_ev(prob, n_trials, odds, "sanrenpuku", cfg)
        tickets.append(
            BetTicket(
                bet_type="sanrenpuku",
                combination=combo_key,
                prob=prob,
                odds=odds,
                ev=ev,
                stake_yen=unit_yen,
            )
        )
        expected_return_yen += unit_yen * ev
        total_stake += unit_yen

    portfolio_ev = (expected_return_yen / total_stake) if total_stake > 0 else 0.0
    box_hit_prob = sim.estimate_sanrenpuku_box_hit_prob(sorted_box)
    return tickets, portfolio_ev, box_hit_prob


def build_sanrenpuku_form12_combos(
    col1: list[int],
    col2: list[int],
    col3: list[int],
) -> list[tuple[int, int, int]]:
    """3連複フォーメーションのユニーク組番（昇順タプル・昇順リスト）を生成する。"""
    unique: set[tuple[int, int, int]] = set()
    for a in col1:
        ia = int(a)
        for b in col2:
            ib = int(b)
            if ib == ia:
                continue
            for c in col3:
                ic = int(c)
                if ic == ia or ic == ib:
                    continue
                unique.add(tuple(sorted((ia, ib, ic))))
    return sorted(unique)


def evaluate_sanrenpuku_form12_ev(
    sim: RaceSimulationResult,
    col1: list[int],
    col2: list[int],
    col3: list[int],
    sanrenpuku_odds: dict[str, float],
    unit_yen: int = 100,
    shrinkage: Optional[EvShrinkageConfig] = None,
) -> tuple[list[BetTicket], float, float]:
    """3連複7頭12点フォーメーションの全12点について保守的EV（収縮＋上限クリップ）を算出する。"""
    tris = build_sanrenpuku_form12_combos(col1, col2, col3)
    if not tris:
        return [], 0.0, 0.0

    cfg = shrinkage if shrinkage is not None else DEFAULT_EV_SHRINKAGE
    n_trials = int(sim.ranks_matrix.shape[0])
    tickets: list[BetTicket] = []
    expected_return_yen = 0.0
    total_stake = 0

    for tri in tris:
        combo_key = format_combo(tri)
        prob = sim.estimate_combo_prob("sanrenpuku", tri)
        odds = float(sanrenpuku_odds.get(combo_key, 0.0))
        _, ev = compute_shrunk_ticket_ev(prob, n_trials, odds, "sanrenpuku", cfg)
        tickets.append(
            BetTicket(
                bet_type="sanrenpuku",
                combination=combo_key,
                prob=prob,
                odds=odds,
                ev=ev,
                stake_yen=unit_yen,
            )
        )
        expected_return_yen += unit_yen * ev
        total_stake += unit_yen

    portfolio_ev = (expected_return_yen / total_stake) if total_stake > 0 else 0.0
    hit_prob = sim.estimate_sanrenpuku_form12_hit_prob(col1, col2, col3)
    return tickets, portfolio_ev, hit_prob


def settle_tickets_against_payouts(
    tickets: list[BetTicket],
    payouts_by_type: dict[str, dict[str, int]],
) -> tuple[int, int, bool]:
    """確定払戻金（100円あたり払戻円）と照合し、(投資額, 払戻額, 的中フラグ) を1円単位で厳密精算する。"""
    total_stake = 0
    total_return = 0
    hit_any = False

    for t in tickets:
        total_stake += t.stake_yen
        pay_100 = payouts_by_type.get(t.bet_type, {}).get(t.combination, 0)
        if pay_100 > 0:
            total_return += int(round((t.stake_yen / 100.0) * pay_100))
            hit_any = True

    return total_stake, total_return, hit_any
