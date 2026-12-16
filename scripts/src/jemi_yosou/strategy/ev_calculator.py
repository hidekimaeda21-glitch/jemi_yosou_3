"""期待値（EV = 予測確率 × netkeibaオッズ）算出＆科学的 BUY / SKIP 判定エンジン。

プロ実務上のノイズ防御：
- 1,000回モンテカルロ試走では、極端な大穴馬（単勝200倍等）がたまたま2回勝つだけで
  `0.002 × 200 = 0.40`〜過大分散により誤った高EVが生じ得る。
- そのため、最小的中確率フロア（`min_prob`）およびオッズ信頼上限（`max_odds`）を券種別に設け、
  統計的に信頼できる期待値エッジのみを `BUY` 対象として厳選する。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Optional

from jemi_yosou.simulation.monte_carlo import RaceSimulationResult


@dataclass(frozen=True)
class BetTicket:
    bet_type: str  # tansho / umaren / wide / sanrenpuku
    combination: str  # 正規化済み組番 ("7", "4-10", "4-9-10")
    prob: float  # Layer 4 1,000回MC試走から直接算出した的中確率
    odds: float  # netkeiba オッズ（ワイドは保守的に下限オッズ）
    ev: float  # prob * odds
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
) -> tuple[list[BetTicket], float, float]:
    """3連複5頭BOX（10点 × 100円 = 1,000円固定）の全10点についてMC直接確率×オッズから期待値を算出する。"""
    sorted_box = sorted(int(x) for x in box_numbers)
    if len(sorted_box) < 3:
        return [], 0.0, 0.0

    tickets: list[BetTicket] = []
    expected_return_yen = 0.0
    total_stake = 0

    for tri in combinations(sorted_box, 3):
        combo_key = format_combo(tri)
        prob = sim.estimate_combo_prob("sanrenpuku", tri)
        odds = float(sanrenpuku_odds.get(combo_key, 0.0))
        ev = prob * odds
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
