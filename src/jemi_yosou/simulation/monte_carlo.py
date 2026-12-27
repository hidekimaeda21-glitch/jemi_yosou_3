"""Layer 4：展開・枠順・進路詰まりの1,000回モンテカルロ・シミュレーションエンジン。

数学的・構造的保証：
1. 直交分離（重複ゼロ）：
   - 入力は `FeatureRegistryGuard.validate_layer4_inputs()` で厳格検証し、
     Layer 3 出力（`l3_latent_ability`, `l3_base_win_prob`, `l3_base_place_prob`）と
     Layer 4 専用変数のみを受け取る。L1/L2生特徴量の再投入は例外で即座に遮断する。
2. Gumbel-Max（Plackett-Luce）厳密整合：
   - 展開・枠順・詰まり係数が 0 のとき、$S_i^{(m)} = \\log P_{\\text{base}}(i) + \\epsilon_i^{(m)}$
     ($\\epsilon \\sim \\text{Gumbel}(0,1)$) の1着確率は数学的に $P_{\\text{base}}(i)$ に一致する。
   - したがって二重カウントや不要な確率歪みが発生せず、展開・枠順・詰まりの純粋な差分だけを
     1,000回試走の中で一元計算できる。
3. 再加算の完全禁止：
   - 1,000回試走の順位集計から算出した `l4_final_win_prob` / `l4_final_place_prob` / 同時的中確率が
     そのまま最終予測確率となり、元の Layer 3 スコアへ再加算する処理は存在しない。
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from jemi_yosou.backtest.metrics import evaluate_probabilities
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.simulation.pace_model import sample_pace_regimes
from jemi_yosou.simulation.track_profiles import (
    EmpiricalTrackBiasTable,
    get_course_profile,
)


@dataclass(frozen=True)
class MonteCarloParams:
    """Layer 4 モンテカルロ試走の物理デルタ係数（検証フォールドでリークゼロ校正可能）。"""

    beta_pace: float = 0.18
    beta_draw: float = 0.25
    beta_traffic: float = 0.30
    gumbel_scale: float = 1.0
    beta_reversal: float = 0.0
    beta_l2_match: float = 0.20

    def to_dict(self) -> dict[str, float]:
        return {
            "beta_pace": round(self.beta_pace, 4),
            "beta_draw": round(self.beta_draw, 4),
            "beta_traffic": round(self.beta_traffic, 4),
            "gumbel_scale": round(self.gumbel_scale, 4),
            "beta_reversal": round(self.beta_reversal, 4),
            "beta_l2_match": round(self.beta_l2_match, 4),
        }


@dataclass
class RaceSimulationResult:
    race_id: str
    horse_nums: np.ndarray  # shape: (N,)
    horse_ids: list[str]
    final_win_probs: np.ndarray  # shape: (N,)
    final_top2_probs: np.ndarray  # shape: (N,)
    final_place_probs: np.ndarray  # shape: (N,)
    traffic_risks: np.ndarray  # shape: (N,)
    draw_biases: np.ndarray  # shape: (N,)
    running_styles: list[str]
    early_speed_indices: np.ndarray  # shape: (N,)
    ranks_matrix: np.ndarray  # shape: (n_trials, N), 1-indexed着順
    pace_summary: dict[str, Any]

    def estimate_combo_prob(self, bet_type: str, horse_nums: tuple[int, ...] | list[int]) -> float:
        """MC試走結果から直接、単勝・複勝・馬連・ワイド・3連複の組み合わせ的中確率を算出する。"""
        idx_map = {int(hn): i for i, hn in enumerate(self.horse_nums)}
        try:
            idxs = [idx_map[int(hn)] for hn in horse_nums]
        except KeyError:
            return 0.0

        ranks = self.ranks_matrix
        if bet_type == "tansho" and len(idxs) == 1:
            return float(np.mean(ranks[:, idxs[0]] == 1))
        if bet_type == "fukusho" and len(idxs) == 1:
            n_h = ranks.shape[1]
            top_k = 3 if n_h >= 8 else (2 if n_h >= 5 else min(1, n_h))
            return float(np.mean(ranks[:, idxs[0]] <= top_k))
        if bet_type == "umaren" and len(idxs) == 2:
            hit = (ranks[:, idxs[0]] <= 2) & (ranks[:, idxs[1]] <= 2)
            return float(np.mean(hit))
        if bet_type == "wide" and len(idxs) == 2:
            hit = (ranks[:, idxs[0]] <= 3) & (ranks[:, idxs[1]] <= 3)
            return float(np.mean(hit))
        if bet_type == "sanrenpuku" and len(idxs) == 3:
            hit = (ranks[:, idxs[0]] <= 3) & (ranks[:, idxs[1]] <= 3) & (ranks[:, idxs[2]] <= 3)
            return float(np.mean(hit))
        return 0.0

    def estimate_sanrenpuku_box_hit_prob(self, box_horse_nums: list[int]) -> float:
        """指定BOX馬番群の中に1〜3着の3頭すべてが含まれる確率を1,000回試走から直接算出する。"""
        idx_map = {int(hn): i for i, hn in enumerate(self.horse_nums)}
        idxs = [idx_map[int(hn)] for hn in box_horse_nums if int(hn) in idx_map]
        if len(idxs) < 3:
            return 0.0
        # 各試走でBOX内から3着以内に入った馬の頭数が3頭ちょうどなら的中
        in_top3_count = np.sum(self.ranks_matrix[:, idxs] <= 3, axis=1)
        return float(np.mean(in_top3_count >= 3))

    def estimate_sanrenpuku_form12_hit_prob(
        self,
        col1: list[int],
        col2: list[int],
        col3: list[int],
    ) -> float:
        """3連複フォーメーション（1頭目1頭 / 2頭目3頭 / 3頭目6頭＝12点）の的中確率をMC試走から直接算出する。"""
        idx_map = {int(hn): i for i, hn in enumerate(self.horse_nums)}
        c1 = [idx_map[int(hn)] for hn in col1 if int(hn) in idx_map]
        c2 = [idx_map[int(hn)] for hn in col2 if int(hn) in idx_map]
        c3 = [idx_map[int(hn)] for hn in col3 if int(hn) in idx_map]
        if len(c1) < 1 or len(c2) < 1 or len(c3) < 2:
            return 0.0
        top3 = self.ranks_matrix <= 3
        hit_c1 = np.any(top3[:, c1], axis=1)
        hit_c2 = np.sum(top3[:, c2], axis=1) >= 1
        hit_c3 = np.sum(top3[:, c3], axis=1) >= 2
        return float(np.mean(hit_c1 & hit_c2 & hit_c3))


class Layer4MonteCarloSimulator:
    """展開・枠順・馬群詰まり・同条件展開逆転を1,000回試走で一元計算するベクトル化シミュレータ。"""

    def __init__(
        self,
        guard: FeatureRegistryGuard,
        track_bias_table: Optional[EmpiricalTrackBiasTable] = None,
        params: Optional[MonteCarloParams] = None,
        n_trials: int = 5000,
        random_seed: int = 42,
    ) -> None:
        self.guard = guard
        self.track_bias_table = track_bias_table or EmpiricalTrackBiasTable()
        self.params = params or MonteCarloParams()
        self.n_trials = int(n_trials)
        self.random_seed = int(random_seed)

    def simulate_race(
        self,
        race_id: str,
        venue_code: str,
        surface: str,
        race_l4_df: pd.DataFrame,
        params_override: Optional[MonteCarloParams] = None,
        course_attrition_index: float = 0.50,
    ) -> RaceSimulationResult:
        """1レース分の1,000回モンテカルロ試走を実行し、最終着順確率分布を算出する。"""
        required_l4_inputs = [
            "l3_latent_ability",
            "l3_base_win_prob",
            "l3_base_place_prob",
            "l4_frame_num",
            "l4_horse_num",
            "l4_early_speed_index",
            "l4_running_style",
            "l4_field_size",
        ]
        # 直交性ガード：許可されていない列（L1/L2特徴量やオッズ）が渡されたら即座に例外送出
        check_cols = [c for c in race_l4_df.columns if c not in {"race_id", "horse_id", "horse_name"}]
        self.guard.validate_layer4_inputs(check_cols)
        for req in required_l4_inputs:
            if req not in race_l4_df.columns:
                raise ValueError(f"Layer 4 入力に必須列が不足しています: {req}")

        p = params_override or self.params
        n_horses = len(race_l4_df)
        n_trials = self.n_trials

        # レースIDごとにプロセス横断で完全決定論的なシードを生成（同一レースは常に100%再現可能）
        race_hash = zlib.crc32(str(race_id).encode("utf-8")) & 0x7FFFFFFF
        race_seed = (self.random_seed + race_hash) % (2**32 - 1)
        rng = np.random.default_rng(race_seed)

        horse_nums = race_l4_df["l4_horse_num"].to_numpy(dtype=int)
        horse_ids = race_l4_df["horse_id"].astype(str).tolist()
        frame_nums = race_l4_df["l4_frame_num"].fillna(4).to_numpy(dtype=int)
        early_idx = np.clip(race_l4_df["l4_early_speed_index"].fillna(0.5).to_numpy(dtype=float), 0.0, 1.0)
        styles = race_l4_df["l4_running_style"].fillna("SASHI").astype(str).tolist()
        mu = race_l4_df["l3_latent_ability"].to_numpy(dtype=float)

        # オプショナル L4 専用変数（同条件上がり1〜2位実績・L2狙い目条件一致度）
        fast3f_flag = (
            np.clip(race_l4_df["l4_same_cond_fast3f_flag"].fillna(0.0).to_numpy(dtype=float), 0.0, 1.0)
            if "l4_same_cond_fast3f_flag" in race_l4_df.columns
            else np.zeros(n_horses, dtype=float)
        )
        l2_match_boost = (
            np.clip(race_l4_df["l4_l2_cond_match_boost"].fillna(0.0).to_numpy(dtype=float), 0.0, 1.0)
            if "l4_l2_cond_match_boost" in race_l4_df.columns
            else np.zeros(n_horses, dtype=float)
        )

        prof = get_course_profile(venue_code)

        # 1) 展開ペース生成（n_trials,）
        z_pace, pace_summary = sample_pace_regimes(early_idx, n_trials=n_trials, rng=rng)

        # 脚質位置スコア：先行ほど負(-0.5)、後方ほど正(+0.5)
        pos_centered = early_idx - 0.50  # shape: (N,)
        delta_pace = (z_pace[:, None] * pos_centered[None, :]) - (prof.front_bias_base * pos_centered[None, :] * 0.5)
        delta_pace = delta_pace - delta_pace.mean(axis=1, keepdims=True)

        # 2) 枠順・距離ロスバイアス（N,）
        raw_draw = np.array(
            [self.track_bias_table.get_draw_bias(venue_code, surface, int(fn)) for fn in frame_nums],
            dtype=float,
        )
        draw_noise = rng.normal(loc=1.0, scale=0.25, size=(n_trials, 1))
        delta_draw = draw_noise * (raw_draw[None, :] - raw_draw.mean())

        # 3) 馬群詰まり（進路塞がり）リスク（N,）
        inner_factor = np.clip((5.0 - frame_nums) / 4.0, 0.0, 1.0)
        behind_factor = np.clip((early_idx - 0.35) / 0.65, 0.0, 1.0)
        crowd_factor = np.clip((n_horses - 8.0) / 10.0, 0.0, 1.0)
        compact_factor = 0.5 + 0.5 * prof.compactness
        traffic_prob = np.clip(
            0.015 + 0.18 * inner_factor * behind_factor * crowd_factor * compact_factor,
            0.01,
            0.25,
        )
        blocked = rng.random(size=(n_trials, n_horses)) < traffic_prob[None, :]
        block_severity = rng.uniform(0.6, 1.4, size=(n_trials, n_horses))
        delta_traffic = -blocked.astype(float) * block_severity

        # 4) 展開逆転ブースト（ハイペース消耗戦の試走回のみ、差し・追込×同条件上がり1〜2位実績へ適用）
        #    および L2映像メモDBの狙い目条件一致時の微調整（MC試走内で1回だけ一元計算）
        high_pace_intensity = np.clip((z_pace - 0.35) / 1.0, 0.0, 1.5)[:, None]
        closer_eligibility = (early_idx >= 0.45).astype(float)[None, :]
        course_scale = 0.6 + 0.8 * float(np.clip(course_attrition_index, 0.0, 1.0))
        delta_reversal = high_pace_intensity * closer_eligibility * fast3f_flag[None, :] * course_scale
        if np.any(delta_reversal > 0):
            delta_reversal = delta_reversal - delta_reversal.mean(axis=1, keepdims=True)

        delta_l2_match = np.broadcast_to(l2_match_boost[None, :], (n_trials, n_horses))
        if np.any(l2_match_boost > 0):
            delta_l2_match = delta_l2_match - delta_l2_match.mean(axis=1, keepdims=True)

        # 5) Gumbel(0, scale) ノイズ合成によるパフォーマンス計算
        gumbel_eps = rng.gumbel(loc=0.0, scale=p.gumbel_scale, size=(n_trials, n_horses))
        scores = (
            mu[None, :]
            + p.beta_pace * delta_pace
            + p.beta_draw * delta_draw
            + p.beta_traffic * delta_traffic
            + p.beta_reversal * delta_reversal
            + p.beta_l2_match * delta_l2_match
            + gumbel_eps
        )

        # 6) 全試走の着順（1-indexed）をベクトル計算（uint8でメモリ・スナップショット容量を1/8圧縮）
        rank_dtype = np.uint8 if n_horses <= 255 else np.int16
        order = np.argsort(-scores, axis=1)
        ranks = np.empty((n_trials, n_horses), dtype=rank_dtype)
        trial_idx = np.arange(n_trials)[:, None]
        ranks[trial_idx, order] = np.arange(1, n_horses + 1, dtype=rank_dtype)[None, :]

        # 7) 最終確率の直接集計（ベイズ・ラプラス平滑化で0回スパイクを防止しつつ確率和1.0/2.0/3.0を厳密保存）
        alpha_laplace = 2.0
        win_counts = np.sum(ranks == 1, axis=0, dtype=float)
        top2_counts = np.sum(ranks <= min(2, n_horses), axis=0, dtype=float)
        place_k = 3 if n_horses >= 8 else (2 if n_horses >= 5 else min(1, n_horses))
        place_counts = np.sum(ranks <= place_k, axis=0, dtype=float)

        denom = float(n_trials) + alpha_laplace
        final_win = (win_counts + alpha_laplace * (1.0 / n_horses)) / denom
        final_top2 = (top2_counts + alpha_laplace * (min(2, n_horses) / n_horses)) / denom
        final_place = (place_counts + alpha_laplace * (place_k / n_horses)) / denom

        return RaceSimulationResult(
            race_id=race_id,
            horse_nums=horse_nums,
            horse_ids=horse_ids,
            final_win_probs=final_win,
            final_top2_probs=final_top2,
            final_place_probs=final_place,
            traffic_risks=traffic_prob,
            draw_biases=raw_draw,
            running_styles=styles,
            early_speed_indices=early_idx,
            ranks_matrix=ranks,
            pace_summary=pace_summary,
        )

    def simulate_batch(
        self,
        l4_df: pd.DataFrame,
        race_meta_map: dict[str, tuple[str, str]],
        params_override: Optional[MonteCarloParams] = None,
        course_attrition_map: Optional[dict[str, float]] = None,
    ) -> tuple[pd.DataFrame, dict[str, RaceSimulationResult]]:
        """複数レースを一括1,000回試走し、各馬の最終勝率・複勝率DataFrameとレース別試走結果を返す。"""
        rows: list[dict[str, Any]] = []
        results_by_race: dict[str, RaceSimulationResult] = {}

        for rid, grp in l4_df.groupby("race_id", sort=False):
            venue_code, surface = race_meta_map.get(str(rid), (str(rid)[4:6], "turf"))
            attrition = course_attrition_map.get(str(rid), 0.50) if course_attrition_map else 0.50
            res = self.simulate_race(
                race_id=str(rid),
                venue_code=venue_code,
                surface=surface,
                race_l4_df=grp,
                params_override=params_override,
                course_attrition_index=attrition,
            )
            results_by_race[str(rid)] = res
            for i in range(len(res.horse_ids)):
                rows.append(
                    {
                        "race_id": str(rid),
                        "horse_id": res.horse_ids[i],
                        "horse_num": int(res.horse_nums[i]),
                        "l4_final_win_prob": float(res.final_win_probs[i]),
                        "l4_final_top2_prob": float(res.final_top2_probs[i]),
                        "l4_final_place_prob": float(res.final_place_probs[i]),
                        "l4_traffic_risk": float(res.traffic_risks[i]),
                        "l4_draw_bias": float(res.draw_biases[i]),
                        "l4_running_style": res.running_styles[i],
                        "l4_early_speed_index": float(res.early_speed_indices[i]),
                    }
                )

        return pd.DataFrame(rows), results_by_race


def calibrate_mc_params_on_validation(
    simulator: Layer4MonteCarloSimulator,
    val_l4_df: pd.DataFrame,
    val_targets_df: pd.DataFrame,
    race_meta_map: dict[str, tuple[str, str]],
    calibration_n_trials: int = 1000,
    course_attrition_map: Optional[dict[str, float]] = None,
    include_reversal_candidates: bool = False,
) -> tuple[MonteCarloParams, dict[str, Any]]:
    """検証データ（テスト期間外）のみで Layer 4 の展開・枠順・詰まり係数と温度スケールをリークゼロ校正する。"""
    candidates = [
        MonteCarloParams(0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        MonteCarloParams(0.05, 0.10, 0.08, 1.0, 0.0, 0.0),
        MonteCarloParams(0.08, 0.15, 0.12, 0.95, 0.0, 0.0),
        MonteCarloParams(0.10, 0.15, 0.12, 1.05, 0.0, 0.0),
        MonteCarloParams(0.12, 0.25, 0.18, 1.0, 0.0, 0.0),
        MonteCarloParams(0.10, 0.20, 0.15, 1.12, 0.0, 0.0),
        MonteCarloParams(0.08, 0.20, 0.15, 1.18, 0.0, 0.0),
    ]
    if include_reversal_candidates:
        candidates.extend(
            [
                MonteCarloParams(0.08, 0.15, 0.12, 1.0, 0.15, 0.0),
                MonteCarloParams(0.10, 0.20, 0.15, 1.05, 0.22, 0.0),
                MonteCarloParams(0.05, 0.10, 0.08, 1.05, 0.22, 0.0),
            ]
        )
    best_params = candidates[0]
    best_score = float("inf")
    trials_log: list[dict[str, Any]] = []

    target_keyed = val_targets_df[["race_id", "horse_id", "target_win", "target_place"]]
    cal_trials = min(simulator.n_trials, int(calibration_n_trials))
    cal_sim = (
        simulator
        if cal_trials == simulator.n_trials
        else Layer4MonteCarloSimulator(
            guard=simulator.guard,
            track_bias_table=simulator.track_bias_table,
            params=simulator.params,
            n_trials=cal_trials,
            random_seed=simulator.random_seed,
        )
    )

    for cand in candidates:
        sim_df, _ = cal_sim.simulate_batch(
            val_l4_df,
            race_meta_map,
            params_override=cand,
            course_attrition_map=course_attrition_map,
        )
        merged = target_keyed.merge(sim_df, on=["race_id", "horse_id"], how="inner")
        m_win = evaluate_probabilities(
            merged["target_win"].to_numpy(),
            merged["l4_final_win_prob"].to_numpy(),
            merged["race_id"].to_numpy(),
        )
        m_plc = evaluate_probabilities(
            merged["target_place"].to_numpy(),
            merged["l4_final_place_prob"].to_numpy(),
            merged["race_id"].to_numpy(),
        )
        # 1着LogLossと3着内LogLossの合成スコアで選択
        score = 0.5 * m_win.log_loss + 0.5 * m_plc.log_loss
        trials_log.append(
            {
                "params": cand.to_dict(),
                "win_log_loss": round(m_win.log_loss, 5),
                "place_log_loss": round(m_plc.log_loss, 5),
                "composite_loss": round(score, 5),
            }
        )
        if score < best_score:
            best_score = score
            best_params = cand

    # 本番での L2 手動特注一致係数（校正中は該当列が無いため影響0）のみ引き継ぐ
    final_params = MonteCarloParams(
        beta_pace=best_params.beta_pace,
        beta_draw=best_params.beta_draw,
        beta_traffic=best_params.beta_traffic,
        gumbel_scale=best_params.gumbel_scale,
        beta_reversal=best_params.beta_reversal,
        beta_l2_match=simulator.params.beta_l2_match,
    )
    return final_params, {"selected": final_params.to_dict(), "candidates": trials_log}
