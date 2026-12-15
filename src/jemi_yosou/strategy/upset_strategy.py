"""展開逆転による人気薄（穴馬）抽出 ＆ ヒモ・抑え専用 EV 買い目生成エンジン。

【買い目生成の絶対ルール】
1. 軸馬にはしない（ヒモ・抑え専用）：
   - 抽出された展開逆転候補（最大1〜2頭）は、1着固定軸や単勝大口投資には絶対に使わず、
     AI本命軸からの「3連複3列目（ヒモ：100円）」または「抑えワイド（100〜200円）」専用とする。
2. 能力裏付けのない単なる大穴は除外：
   - 同コース・同距離帯での連対実績（1〜2着）または同条件上がり3F 1〜2位実績が1回以上あること
     （例外：人間がL2映像メモDBで狙い目条件タグを明示登録して一致した特注馬は優先許容）。
3. 期待値（EV）フィルター厳守：
   - 穴馬を組み込んだ買い目であっても、`EV = P_MC(combo) × 実オッズ >= upset_ev_threshold`（デフォルト 1.50）
     を満たす買い目のみ最終出力し、トリガミや無制限な点数増加を構造的に防止する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from jemi_yosou.simulation.course_history import CoursePacePattern, HorseReversalEvidence
from jemi_yosou.simulation.monte_carlo import RaceSimulationResult
from jemi_yosou.strategy.ev_calculator import format_combo


@dataclass(frozen=True)
class UpsetCandidate:
    horse_num: int
    horse_id: str
    horse_name: str
    win_odds: float
    popularity: Optional[int]
    running_style: str
    l4_final_win_prob: float
    l4_final_place_prob: float
    score: float
    badges: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "horse_num": int(self.horse_num),
            "horse_id": self.horse_id,
            "horse_name": self.horse_name,
            "win_odds": round(float(self.win_odds), 1),
            "popularity": self.popularity,
            "running_style": self.running_style,
            "l4_final_win_prob": round(float(self.l4_final_win_prob), 5),
            "l4_final_place_prob": round(float(self.l4_final_place_prob), 5),
            "badges": list(self.badges),
            "reasons": list(self.reasons),
            "summary": " / ".join(self.reasons),
        }


@dataclass(frozen=True)
class UpsetOverlayBet:
    bet_type: str  # "sanrenpuku" or "wide"
    combination: str  # 正規化済み組番
    role: str  # "sanrenpuku_3rd_himo" or "wide_osae"
    upset_horse_num: int
    upset_horse_name: str
    prob: float
    odds: float
    ev: float
    stake_yen: int
    badges: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "bet_type": self.bet_type,
            "combination": self.combination,
            "role": self.role,
            "is_upset_bet": True,
            "upset_horse_num": int(self.upset_horse_num),
            "upset_horse_name": self.upset_horse_name,
            "prob": round(float(self.prob), 5),
            "odds": round(float(self.odds), 2),
            "ev": round(float(self.ev), 4),
            "stake_yen": int(self.stake_yen),
            "badges": list(self.badges),
            "reason": self.reason,
        }


def extract_upset_candidates(
    sim: RaceSimulationResult,
    course_pattern: CoursePacePattern,
    horse_info_map: dict[int, dict[str, Any]],
    tansho_odds: dict[str, float],
    evidence_by_hnum: dict[int, HorseReversalEvidence],
    l2_match_by_hnum: dict[int, dict[str, Any]],
    max_candidates: int = 2,
    odds_min: float = 15.0,
    odds_max: float = 60.0,
) -> list[UpsetCandidate]:
    """人気薄ゾーン（単勝15〜60倍 / 6〜12番人気前後、またはL2条件一致特注馬）から展開逆転穴馬を最大2頭抽出する。"""
    # 単勝オッズから人気順を算出（オッズ未取得馬は後ろ）
    odds_pairs: list[tuple[int, float]] = []
    for hn in sim.horse_nums:
        o = float(tansho_odds.get(str(int(hn)), horse_info_map.get(int(hn), {}).get("win_odds") or 0.0))
        odds_pairs.append((int(hn), o if o > 0 else 9999.0))
    odds_pairs.sort(key=lambda x: x[1])
    pop_rank_map = {hn: idx for idx, (hn, o) in enumerate(odds_pairs, start=1) if o < 9999.0}

    pace_dist = sim.pace_summary.get("pace_distribution") or {}
    high_pace_prob = float(pace_dist.get("HIGH", 0.0))
    is_high_pace_setup = high_pace_prob >= 0.30 or course_pattern.pattern_code == "HIGH_PACE_ATTRITION"

    # AI本命最上位馬（1着確率・3着内確率1位）は軸馬のため穴馬枠からは除外
    top_axis_hnum = int(sim.horse_nums[int(sim.final_place_probs.argmax())]) if len(sim.horse_nums) else -1

    candidates: list[UpsetCandidate] = []
    for idx in range(len(sim.horse_nums)):
        hn = int(sim.horse_nums[idx])
        if hn == top_axis_hnum:
            continue

        hi = horse_info_map.get(hn, {})
        hid = str(sim.horse_ids[idx])
        hname = str(hi.get("horse_name") or f"馬{hn}")
        style = sim.running_styles[idx]
        early_idx = float(sim.early_speed_indices[idx])
        w_odds = float(tansho_odds.get(str(hn), hi.get("win_odds") or 0.0))
        pop = pop_rank_map.get(hn)

        evid = evidence_by_hnum.get(hn)
        l2m = l2_match_by_hnum.get(hn) or {}
        l2_matched = bool(l2m.get("matched", False))
        l2_pos_flag = bool(l2m.get("has_positive_visual_flag", False))

        # 人気薄ゾーン判定（6〜12番人気前後 OR 単勝15〜60倍）
        # L2映像メモ狙い目条件一致馬は6倍以上の中穴〜穴馬まで優先許容
        in_upset_odds_zone = (odds_min <= w_odds <= odds_max) or (pop is not None and 6 <= pop <= 12 and w_odds >= 10.0)
        if not in_upset_odds_zone and not (l2_matched and w_odds >= 6.0):
            continue

        # 能力裏付けチェック（L2特注条件一致以外は、同条件連対または上がり1〜2位実績が必須）
        has_backing = bool(evid and evid.has_same_cond_backing)
        if not has_backing and not l2_matched:
            continue

        badges: list[str] = []
        reasons: list[str] = []
        score = 0.0

        # トリガー①：ハイペース消耗戦 × 後方/差し × 同条件上がり1〜2位実績
        is_closer = style in {"SASHI", "OIKOMI"} or early_idx >= 0.45
        if is_high_pace_setup and is_closer and evid and evid.same_cond_fast3f_count >= 1:
            badges.append("展開逆転穴")
            badges.append("上がり最速実績")
            rank_txt = f"{evid.best_same_cond_last3f_rank}位" if evid.best_same_cond_last3f_rank else "上位"
            pace_txt = "ハイペース想定" if high_pace_prob >= 0.30 else "過去同条件が消耗戦傾向"
            reasons.append(f"{pace_txt}＋同条件上がり{rank_txt}実績({evid.same_cond_fast3f_count}回)")
            score += 2.2 + 0.5 * min(evid.same_cond_fast3f_count, 3)

        # トリガー②：前走展開不向き・不利敗退の救済（隠れ能力抽出）
        if evid and (evid.prev_loss_fast3f or evid.prev_slow_stuck_closer):
            if "上がり最速実績" not in badges and evid.prev_loss_fast3f:
                badges.append("上がり最速実績")
            if "展開逆転穴" not in badges:
                badges.append("展開逆転穴")
            if evid.prev_loss_fast3f:
                reasons.append(f"前走{evid.prev_finish_pos}着も上がり{evid.prev_last3f_rank}位で脚余し")
                score += 1.8
            elif evid.prev_slow_stuck_closer:
                reasons.append(f"前走後方から展開不向きで{evid.prev_finish_pos}着敗退（見直し可）")
                score += 1.4

        if l2_pos_flag and not l2_matched:
            badges.append("L2映像不利救済")
            reasons.append(f"L2映像メモ({l2m.get('memo') or '前走不利・余力あり'})")
            score += 1.6

        # トリガー③：L2映像メモDBの狙い目条件一致（人間の直感特注枠）
        if l2_matched:
            badges.append("L2映像メモ一致")
            cond_txt = "・".join(l2m.get("matched_reasons") or ["狙い目条件一致"])
            memo_txt = l2m.get("memo") or ""
            reasons.append(f"L2特注一致[{cond_txt}]{(':' + memo_txt) if memo_txt else ''}")
            score += 3.0 * float(l2m.get("decay_weight", 1.0))

        # 能力裏付けボーナス（同条件連対実績）
        if evid and evid.same_cond_top2_count >= 1:
            reasons.append(f"同条件連対実績{evid.same_cond_top2_count}回")
            score += 0.8 * min(evid.same_cond_top2_count, 3)

        # 最低1つの展開逆転/救済/L2一致トリガーが必要
        if not badges:
            continue

        # 1,000回MC試走の3着内確率も加味して極端な無根拠馬を振るい落とす
        mc_place = float(sim.final_place_probs[idx])
        if mc_place < 0.03 and not l2_matched:
            continue
        score += mc_place * 4.0

        # バッジ重複除去（順序維持）
        unique_badges = list(dict.fromkeys(badges))
        candidates.append(
            UpsetCandidate(
                horse_num=hn,
                horse_id=hid,
                horse_name=hname,
                win_odds=w_odds,
                popularity=pop,
                running_style=style,
                l4_final_win_prob=float(sim.final_win_probs[idx]),
                l4_final_place_prob=mc_place,
                score=score,
                badges=unique_badges,
                reasons=reasons,
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:max_candidates]


def build_upset_overlay_bets(
    sim: RaceSimulationResult,
    upset_candidates: list[UpsetCandidate],
    box5_numbers: list[int],
    wide_odds: dict[str, float],
    sanrenpuku_odds: dict[str, float],
    ev_threshold: float = 1.50,
    max_wide_bets: int = 2,
    max_sanrenpuku_bets: int = 4,
    min_wide_prob: float = 0.04,
    min_sanrenpuku_prob: float = 0.008,
) -> list[UpsetOverlayBet]:
    """抽出された穴馬（最大1〜2頭）を本命軸のヒモ・抑え専用として EV>=1.50 の買い目のみ生成する。

    - 穴馬を1着固定軸や単勝大口投資には絶対に使わない。
    - 3連複3列目（ヒモ：100円）およびワイド相手（100〜200円抑え）のみを生成し、
      1,000回MC直接同時確率 × 実オッズ >= ev_threshold (1.50) で厳格フィルタする。
    """
    if not upset_candidates or len(sim.horse_nums) < 6:
        return []

    upset_nums = {c.horse_num for c in upset_candidates}

    # 本命軸1頭（AI 3着内確率最上位の非穴馬）と2列目相手（BOX5内の有力馬2〜3頭）を選出
    ranked_by_place = sorted(
        [(int(hn), float(p)) for hn, p in zip(sim.horse_nums, sim.final_place_probs)],
        key=lambda x: x[1],
        reverse=True,
    )
    non_upset_ranked = [hn for hn, _ in ranked_by_place if hn not in upset_nums]
    if len(non_upset_ranked) < 2:
        return []

    axis_hnum = non_upset_ranked[0]
    # 2列目相手：BOX5に含まれる非穴馬のうち上位3頭（不足時はランキング上位から補完）
    second_col = [hn for hn in non_upset_ranked[1:] if hn in box5_numbers][:3]
    if len(second_col) < 2:
        second_col = non_upset_ranked[1:4]

    wide_bets: list[UpsetOverlayBet] = []
    sanren_bets: list[UpsetOverlayBet] = []

    for cand in upset_candidates:
        u_hn = cand.horse_num
        base_reason = "・".join(cand.reasons[:2]) if cand.reasons else "展開逆転候補"

        # 1) 抑えワイド（本命軸 - 穴馬：100〜200円）
        if wide_odds:
            w_combo = format_combo((axis_hnum, u_hn))
            w_o = float(wide_odds.get(w_combo, 0.0))
            if w_o > 1.0:
                w_p = sim.estimate_combo_prob("wide", (axis_hnum, u_hn))
                w_ev = w_p * w_o
                if w_p >= min_wide_prob and w_ev >= ev_threshold:
                    stake = 200 if w_ev >= 2.0 else 100
                    wide_bets.append(
                        UpsetOverlayBet(
                            bet_type="wide",
                            combination=w_combo,
                            role="wide_osae",
                            upset_horse_num=u_hn,
                            upset_horse_name=cand.horse_name,
                            prob=w_p,
                            odds=w_o,
                            ev=w_ev,
                            stake_yen=stake,
                            badges=cand.badges,
                            reason=f"{base_reason}によりワイド相手({stake}円抑え)に追加",
                        )
                    )

        # 2) 3連複3列目ヒモ（本命軸 - 2列目有力相手 - 穴馬：100円）
        if sanrenpuku_odds:
            for partner in second_col:
                if partner == axis_hnum or partner == u_hn:
                    continue
                s_combo = format_combo((axis_hnum, partner, u_hn))
                s_o = float(sanrenpuku_odds.get(s_combo, 0.0))
                if s_o <= 1.0:
                    continue
                s_p = sim.estimate_combo_prob("sanrenpuku", (axis_hnum, partner, u_hn))
                s_ev = s_p * s_o
                if s_p >= min_sanrenpuku_prob and s_ev >= ev_threshold:
                    sanren_bets.append(
                        UpsetOverlayBet(
                            bet_type="sanrenpuku",
                            combination=s_combo,
                            role="sanrenpuku_3rd_himo",
                            upset_horse_num=u_hn,
                            upset_horse_name=cand.horse_name,
                            prob=s_p,
                            odds=s_o,
                            ev=s_ev,
                            stake_yen=100,
                            badges=cand.badges,
                            reason=f"{base_reason}により3連複3列目ヒモ(100円)に追加",
                        )
                    )

    # 重複組番を排除し EV 上位のみ点数上限内で採用
    def _dedup_top(items: list[UpsetOverlayBet], limit: int) -> list[UpsetOverlayBet]:
        items.sort(key=lambda b: b.ev, reverse=True)
        seen: set[str] = set()
        out: list[UpsetOverlayBet] = []
        for it in items:
            key = f"{it.bet_type}:{it.combination}"
            if key in seen:
                continue
            seen.add(key)
            out.append(it)
            if len(out) >= limit:
                break
        return out

    return _dedup_top(wide_bets, max_wide_bets) + _dedup_top(sanren_bets, max_sanrenpuku_bets)
