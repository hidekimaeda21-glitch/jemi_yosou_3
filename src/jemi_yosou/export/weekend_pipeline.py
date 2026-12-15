"""週末ワンコマンド運用パイプライン＆発走前最新オッズ再取得・EV即時最新化エンジン。

主な機能：
1. `run_weekend_prediction`:
   - 土日（1日または複数開催日）の出馬表・過去5走・最新オッズを SQLite/netkeiba から取得
   - 対象開催日（min_date）より厳密に前（`< target_date`）の確定データのみで学習した
     Layer 3 モデル＋キャリブレータ＋Layer 4 経験バイアス＆1,000回MC試走を実行（未来リーク0）
   - Phase 4 バックテスト実証済み戦略（L3基礎3着内上位5頭 × L4 MC 同時EV判定＋ワイドEV＋3連複F EV）
     により `docs/predictions.json` と `docs/win5.json` を完全互換フォーマットで出力
   - 直前オッズ再取得リフレッシュを数秒で完了させるため、1,000回MC試走スナップショットをローカルキャッシュ保存

2. `refresh_live_odds_and_recompute`:
   - 発走直前に `force_refresh=True` で最新オッズ（単勝・馬連・ワイド・3連複）のみを再取得し、
     保存済みMC試走確率 × 最新オッズから EV・rank・confidence・action(BUY/SKIP)・推奨買い目・WIN5を即時更新する
"""

from __future__ import annotations

import logging
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from jemi_yosou.backtest.phase3_ablation import prepare_layer4_input_frame
from jemi_yosou.config import Settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.export.json_exporter import (
    compute_rank_and_confidence,
    export_compatible_json,
    utc_now_iso,
)
from jemi_yosou.features.layer1_intrinsic import OrthogonalFeatureBuilder
from jemi_yosou.features.layer2_visual import VisualFeatureStore
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.models.lgbm_trainer import Layer3Trainer
from jemi_yosou.scraper.cache_store import HttpCacheStore
from jemi_yosou.scraper.collector import NetkeibaCollector
from jemi_yosou.simulation.monte_carlo import (
    Layer4MonteCarloSimulator,
    RaceSimulationResult,
    calibrate_mc_params_on_validation,
)
from jemi_yosou.simulation.pace_model import Layer4PositionExtractor
from jemi_yosou.simulation.track_profiles import EmpiricalTrackBiasTable
from jemi_yosou.strategy.bet_optimizer import (
    StrategyConfigParams,
    build_pair_ev_decision,
    build_sanrenpuku_box5_decision,
    build_sanrenpuku_formation_ev_decision,
    build_tansho_ev_decision,
)
from jemi_yosou.strategy.win5_engine import build_win5_payload

logger = logging.getLogger(__name__)


@dataclass
class SimulationSnapshot:
    """直前オッズ更新だけで数秒再計算するための 1,000回MC試走キャッシュ。"""

    dates: list[str]
    created_at: str
    race_meta: dict[str, dict[str, Any]]
    l3_probs_by_race: dict[str, dict[int, tuple[float, float]]]  # horse_num -> (l3_win, l3_place)
    horse_info_by_race: dict[str, dict[int, dict[str, Any]]]
    sim_results: dict[str, RaceSimulationResult]
    visual_notes_by_race: dict[str, dict[int, dict[str, Any]]]


def _backfill_start_time_from_http_cache(repo: DatabaseRepository, race_ids: list[str]) -> dict[str, str]:
    """races.start_time が未格納のキャッシュ済みレースから、ネットワーク送信ゼロで発走時刻を復元する。"""
    cache = HttpCacheStore(repo)
    found: dict[str, str] = {}
    for rid in race_ids:
        for url in (
            f"https://race.netkeiba.com/race/shutuba.html?race_id={rid}",
            f"https://race.netkeiba.com/race/result.html?race_id={rid}",
        ):
            cached = cache.get(url, ttl_seconds=None)
            if cached is None:
                continue
            html = cached.decode_text()
            m = re.search(r"(\d{1,2}:\d{2})\s*発走", html)
            if m:
                found[rid] = m.group(1)
                with repo.transaction() as conn:
                    conn.execute("UPDATE races SET start_time = ? WHERE race_id = ?;", (found[rid], rid))
                break
    return found


def _load_latest_odds_for_races(
    repo: DatabaseRepository,
    race_ids: list[str],
) -> dict[str, dict[str, dict[str, float]]]:
    """指定レース群の最新オッズ（単勝・馬連・ワイド・3連複）をSQLiteから取得する。"""
    if not race_ids:
        return {}
    placeholders = ",".join("?" for _ in race_ids)
    odds_map: dict[str, dict[str, dict[str, float]]] = {}

    with repo.connect() as conn:
        # まず odds_snapshots の最新スナップショット（直前更新分が優先）を読む
        for r in conn.execute(
            f"""
            SELECT race_id, bet_type, combination, odds
            FROM odds_snapshots
            WHERE race_id IN ({placeholders})
            ORDER BY fetched_at DESC, id DESC;
            """,
            race_ids,
        ).fetchall():
            bt_dict = odds_map.setdefault(r["race_id"], {}).setdefault(r["bet_type"], {})
            combo = str(r["combination"])
            if combo not in bt_dict:
                bt_dict[combo] = float(r["odds"])

        # 単勝オッズが odds_snapshots にない場合は race_entries.win_odds で補完
        for r in conn.execute(
            f"""
            SELECT race_id, horse_num, win_odds
            FROM race_entries
            WHERE race_id IN ({placeholders}) AND win_odds IS NOT NULL;
            """,
            race_ids,
        ).fetchall():
            t_dict = odds_map.setdefault(r["race_id"], {}).setdefault("tansho", {})
            key = str(int(r["horse_num"]))
            if key not in t_dict:
                t_dict[key] = float(r["win_odds"])

    return odds_map


def _compose_outputs_from_snapshot(
    snapshot: SimulationSnapshot,
    odds_map: dict[str, dict[str, dict[str, float]]],
    box_ev_threshold: float = 1.80,
    wide_ev_threshold: float = 1.25,
    formation_ev_threshold: float = 1.60,
    tansho_ev_threshold: float = 1.30,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """MC試走スナップショットと最新オッズから互換 predictions.json / win5.json ペイロードを組み立てる。"""
    races_out: list[dict[str, Any]] = []
    win5_by_date: dict[str, list[dict[str, Any]]] = {}

    ordered_rids = sorted(
        snapshot.sim_results.keys(),
        key=lambda rid: (
            str(snapshot.race_meta[rid]["race_date"]),
            str(snapshot.race_meta[rid].get("venue_code", "")),
            int(snapshot.race_meta[rid]["race_num"]),
        ),
    )

    for rid in ordered_rids:
        meta = snapshot.race_meta[rid]
        sim = snapshot.sim_results[rid]
        l3_map = snapshot.l3_probs_by_race.get(rid, {})
        hinfo_map = snapshot.horse_info_by_race.get(rid, {})
        vis_map = snapshot.visual_notes_by_race.get(rid, {})
        r_odds = odds_map.get(rid, {})

        tansho_odds = r_odds.get("tansho", {})
        umaren_odds = r_odds.get("umaren", {})
        wide_odds = r_odds.get("wide", {})
        sanrenpuku_odds = r_odds.get("sanrenpuku", {})

        # Phase 4 実証の最良ベースライン：L3基礎3着内確率上位5頭 × L4 1,000回MC同時EV判定
        l3_place_override = {hn: vals[1] for hn, vals in l3_map.items()}
        dec_box = build_sanrenpuku_box5_decision(
            sim=sim,
            sanrenpuku_odds=sanrenpuku_odds,
            ev_threshold=box_ev_threshold,
            min_runners=6,
            place_probs_override=l3_place_override if l3_place_override else None,
            strategy_name="sanrenpuku_box5_ev",
        )
        # ワイドEV厳選（Phase 4で 238R・ROI 105.4% 実証）
        dec_wide = build_pair_ev_decision(
            sim=sim,
            bet_type="wide",
            pair_odds=wide_odds,
            params=StrategyConfigParams(ev_threshold=wide_ev_threshold, min_runners=6),
        )
        # 3連複フォーメーションEV厳選（Phase 4で ROI 107.4%・最大DD 14,560円 実証）
        dec_form = build_sanrenpuku_formation_ev_decision(
            sim=sim,
            sanrenpuku_odds=sanrenpuku_odds,
            params=StrategyConfigParams(ev_threshold=formation_ev_threshold, min_runners=6),
        )
        # 単勝EV参考
        dec_tan = build_tansho_ev_decision(
            sim=sim,
            tansho_odds=tansho_odds,
            params=StrategyConfigParams(ev_threshold=tansho_ev_threshold, min_runners=6),
        )

        # 既存自動購入ツール（buy_sokupat_jemi2.py）の action は 3連複5頭BOX EV基準で厳密判定
        action = dec_box.action
        skip_reason = dec_box.skip_reason
        rank, confidence = compute_rank_and_confidence(
            box_ev=dec_box.expected_ev,
            box_hit_prob=dec_box.hit_prob,
            best_wide_ev=dec_wide.expected_ev,
            action=action,
        )

        optimal_bets: list[dict[str, Any]] = []
        for d in (dec_wide, dec_form, dec_tan):
            if d.action == "BUY":
                for t in d.tickets:
                    optimal_bets.append(t.to_dict())

        # 馬連参考もEV高値があれば追記
        dec_uma = build_pair_ev_decision(
            sim=sim,
            bet_type="umaren",
            pair_odds=umaren_odds,
            params=StrategyConfigParams(ev_threshold=1.60, min_runners=6),
        )
        if dec_uma.action == "BUY":
            for t in dec_uma.tickets[:2]:
                optimal_bets.append(t.to_dict())

        # 全頭出馬表データ構築
        horses_json: list[dict[str, Any]] = []
        for idx in range(len(sim.horse_nums)):
            hn = int(sim.horse_nums[idx])
            hi = hinfo_map.get(hn, {})
            l3_w, l3_p = l3_map.get(hn, (0.0, 0.0))
            l4_w = float(sim.final_win_probs[idx])
            l4_p = float(sim.final_place_probs[idx])
            w_odds = float(tansho_odds.get(str(hn), hi.get("win_odds") or 0.0))
            horses_json.append(
                {
                    "frame_num": hi.get("frame_num"),
                    "horse_num": hn,
                    "horse_id": str(sim.horse_ids[idx]),
                    "horse_name": str(hi.get("horse_name") or ""),
                    "sex_age": f"{hi.get('sex') or ''}{hi.get('age') or ''}",
                    "weight_carried": hi.get("weight_carried"),
                    "jockey_name": hi.get("jockey_name") or "",
                    "trainer_name": hi.get("trainer_name") or "",
                    "horse_weight": hi.get("horse_weight"),
                    "weight_diff": hi.get("weight_diff"),
                    "l3_base_win_prob": round(l3_w, 5),
                    "l3_base_place_prob": round(l3_p, 5),
                    "l4_final_win_prob": round(l4_w, 5),
                    "l4_final_place_prob": round(l4_p, 5),
                    "win_odds": round(w_odds, 1) if w_odds > 0 else 0.0,
                    "win_ev": round(l4_w * w_odds, 4) if w_odds > 0 else 0.0,
                    "running_style": sim.running_styles[idx],
                    "early_speed_index": round(float(sim.early_speed_indices[idx]), 4),
                    "traffic_risk": round(float(sim.traffic_risks[idx]), 4),
                    "draw_bias": round(float(sim.draw_biases[idx]), 4),
                    "in_box5": hn in dec_box.box_numbers,
                    "visual_note_decay": vis_map.get(hn, {"active": False, "weight": 0.0, "summary": None}),
                }
            )
        horses_json.sort(key=lambda x: x["horse_num"])

        race_obj = {
            # --- buy_sokupat_jemi2.py 必須互換キー ---
            "race_date": str(meta["race_date"]),
            "race_no": int(meta["race_num"]),
            "venue": str(meta["venue_name"]),
            "race_name": str(meta["race_name"]),
            "start_time": str(meta.get("start_time") or ""),
            "rank": rank,
            "confidence": confidence,
            "action": action,
            "box_numbers": dec_box.box_numbers,
            # --- 拡張フィールド ---
            "race_id": rid,
            "race_num": int(meta["race_num"]),
            "venue_code": str(meta.get("venue_code") or ""),
            "surface": str(meta.get("surface") or "unknown"),
            "distance": meta.get("distance"),
            "grade_class": str(meta.get("grade_class") or ""),
            "track_condition": meta.get("track_condition"),
            "field_size": int(len(sim.horse_nums)),
            "is_win5_leg": bool(meta.get("is_win5_leg", 0)),
            "skip_reason": skip_reason,
            "baseline_bet": {
                "type": "sanrenpuku_box_5",
                "cost_yen": 1000,
                "expected_value": round(dec_box.expected_ev, 4),
                "hit_prob": round(dec_box.hit_prob, 5),
                "ev_threshold": box_ev_threshold,
                "tickets": [t.to_dict() for t in dec_box.tickets],
            },
            "optimal_bets": optimal_bets,
            "simulation_summary": sim.pace_summary,
            "horses": horses_json,
        }
        races_out.append(race_obj)
        if race_obj["is_win5_leg"]:
            win5_by_date.setdefault(race_obj["race_date"], []).append(race_obj)

    available_dates = sorted(set(snapshot.dates))
    primary_date = available_dates[-1] if available_dates else ""
    now_iso = utc_now_iso()

    predictions_payload = {
        "schema_version": "3.0",
        "prediction_mode": "PRODUCTION",
        "is_production_prediction": True,
        "race_date": primary_date,
        "available_dates": available_dates,
        "generated_at": now_iso,
        "odds_updated_at": now_iso,
        "ev_policy": {
            "sanrenpuku_box5_ev_threshold": box_ev_threshold,
            "wide_ev_threshold": wide_ev_threshold,
            "sanrenpuku_formation_ev_threshold": formation_ev_threshold,
            "tansho_ev_threshold": tansho_ev_threshold,
        },
        "races": races_out,
    }

    # WIN5 対象開催日（日曜等、5レース揃う日を優先）
    win5_date = primary_date
    for d in reversed(available_dates):
        if len(win5_by_date.get(d, [])) >= 5:
            win5_date = d
            break
    win5_payload = build_win5_payload(
        target_date=win5_date,
        win5_race_objects=win5_by_date.get(win5_date, []),
    )
    return predictions_payload, win5_payload


def run_weekend_prediction(
    settings: Settings,
    dates: list[str],
    min_race_num: int = 9,
    max_race_num: int = 12,
    fetch_missing: bool = True,
    refresh_odds: bool = False,
    box_ev_threshold: float = 1.80,
    wide_ev_threshold: float = 1.25,
    output_dir: Optional[Path] = None,
    repo: Optional[DatabaseRepository] = None,
) -> dict[str, Any]:
    """指定開催日（複数可）の全レースをリークゼロ予測・1,000回MC試走し、互換JSONを出力する。"""
    db = repo or DatabaseRepository(settings.db_file)
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    collector = NetkeibaCollector(settings, repo=db)

    target_dates = sorted(set(dates))
    if not target_dates:
        raise ValueError("予測対象の開催日を1日以上指定してください。")

    # 1. 未取得レースがあれば netkeiba から安全収集（開催前出馬表・過去5走・オッズ対応）
    if fetch_missing:
        for d_str in target_dates:
            existing_ids = db.get_race_ids_by_date(d_str)
            if not existing_ids:
                collector.collect_date(
                    race_date=d_str,
                    min_race_num=min_race_num,
                    max_race_num=max_race_num,
                    include_past5=True,
                    include_odds=True,
                    only_finished=False,
                )

    # 2. 対象レース一覧をDBから抽出
    placeholders_d = ",".join("?" for _ in target_dates)
    with db.connect() as conn:
        race_rows = conn.execute(
            f"""
            SELECT * FROM races
            WHERE race_date IN ({placeholders_d})
              AND race_num >= ? AND race_num <= ?
              AND surface != 'obstacle'
            ORDER BY race_date ASC, venue_code ASC, race_num ASC;
            """,
            [*target_dates, min_race_num, max_race_num],
        ).fetchall()

    if not race_rows:
        raise RuntimeError(f"対象開催日 {target_dates} のレースが見つかりません。")

    target_race_ids = [str(r["race_id"]) for r in race_rows]
    # start_time が未格納の既存キャッシュレースから発走時刻をネットワーク送信ゼロで補完
    missing_st = [str(r["race_id"]) for r in race_rows if not r["start_time"]]
    if missing_st:
        backfilled = _backfill_start_time_from_http_cache(db, missing_st)
    else:
        backfilled = {}

    race_meta: dict[str, dict[str, Any]] = {}
    for r in race_rows:
        d = dict(r)
        if not d.get("start_time") and d["race_id"] in backfilled:
            d["start_time"] = backfilled[d["race_id"]]
        race_meta[str(d["race_id"])] = d

    # 3. --refresh-odds 指定時は最新オッズを force_refresh=True で再取得
    if refresh_odds:
        for rid in target_race_ids:
            is_fin = bool(race_meta[rid].get("is_finished", 0))
            try:
                collector.collect_race_odds(
                    race_id=rid,
                    bet_types=("tansho", "fukusho", "umaren", "wide", "sanrenpuku"),
                    is_final=is_fin,
                    force_refresh=True,
                )
            except Exception as exc:
                logger.warning("オッズ再取得スキップ %s: %s", rid, exc)

    # 4. リークゼロ特徴量構築（予測日 <= max(target_dates) まで時系列再生、学習は必ず < min(target_dates) のみ！）
    min_target_date = min(target_dates)
    max_target_date = max(target_dates)

    builder = OrthogonalFeatureBuilder(settings, repo=db)
    all_df, feature_cols = builder.build_dataset(
        start_date=None,
        end_date=max_target_date,
        only_finished=False,  # 開催前出馬表(UPCOMING)も含めて特徴量生成可能
        exclude_obstacle=True,
    )

    # 厳格な時系列分離：学習は必ず min_target_date より前の確定レースのみ
    train_df = all_df[all_df["race_date"] < min_target_date].copy()
    # 学習期間から未確定行があれば除外
    with db.connect() as conn:
        fin_ids = {
            str(r["race_id"])
            for r in conn.execute(
                "SELECT race_id FROM races WHERE is_finished = 1 AND race_date < ?;",
                (min_target_date,),
            ).fetchall()
        }
    train_df = train_df[train_df["race_id"].isin(fin_ids)].copy()
    pred_df = all_df[all_df["race_id"].isin(set(target_race_ids))].copy()

    if train_df.empty or pred_df.empty:
        raise RuntimeError(f"学習データ({len(train_df)}行)または予測対象データ({len(pred_df)}行)が不足しています。")

    # 5. Layer 3 学習（過去確定データのみ）＆ 推論
    trainer = Layer3Trainer(settings, random_seed=settings.simulation.random_seed)
    bundle = trainer.fit_temporal(train_df, feature_cols=feature_cols)
    pred_l3 = bundle.predict_base_probabilities(pred_df, guard=guard)

    # 6. Layer 4 経験バイアス＆MCパラメータ校正（過去確定データのみ）＆ 1,000回MC試走
    with db.connect() as conn:
        bias_df = pd.read_sql_query(
            """
            SELECT r.venue_code, r.surface, e.frame_num, e.finish_pos
            FROM race_entries e
            JOIN races r ON e.race_id = r.race_id
            WHERE r.is_finished = 1 AND r.race_date < ?;
            """,
            conn,
            params=[min_target_date],
        )
    bias_table = EmpiricalTrackBiasTable(prior_strength=80.0).fit(bias_df)

    pos_extractor = Layer4PositionExtractor(db)
    pos_extractor.load_all()

    cal_s, cal_e = bundle.cal_date_range
    val_mc_df = train_df[(train_df["race_date"] >= cal_s) & (train_df["race_date"] <= cal_e)].copy()
    val_l3 = bundle.predict_base_probabilities(val_mc_df, guard=guard)
    val_l4_in, val_meta, _ = prepare_layer4_input_frame(val_l3, db, pos_extractor)

    base_sim = Layer4MonteCarloSimulator(
        guard=guard,
        track_bias_table=bias_table,
        n_trials=settings.simulation.n_trials,
        random_seed=settings.simulation.random_seed,
    )
    best_mc_params, _ = calibrate_mc_params_on_validation(base_sim, val_l4_in, val_mc_df, val_meta)

    pred_l4_in, pred_meta, _ = prepare_layer4_input_frame(pred_l3, db, pos_extractor)
    final_sim = Layer4MonteCarloSimulator(
        guard=guard,
        track_bias_table=bias_table,
        params=best_mc_params,
        n_trials=settings.simulation.n_trials,
        random_seed=settings.simulation.random_seed,
    )
    _, sim_results = final_sim.simulate_batch(pred_l4_in, pred_meta)

    # 7. 出走馬詳細情報・L3確率・Layer 2映像メモを収集してスナップショット化
    placeholders_r = ",".join("?" for _ in target_race_ids)
    horse_info_by_race: dict[str, dict[int, dict[str, Any]]] = {}
    with db.connect() as conn:
        for r in conn.execute(
            f"SELECT * FROM race_entries WHERE race_id IN ({placeholders_r});",
            target_race_ids,
        ).fetchall():
            horse_info_by_race.setdefault(str(r["race_id"]), {})[int(r["horse_num"])] = dict(r)

    # horse_id -> horse_num の対応を用いて L3 基礎確率と L2 映像メモを馬番キーへ整理
    l3_probs_by_race: dict[str, dict[int, tuple[float, float]]] = {}
    visual_notes_by_race: dict[str, dict[int, dict[str, Any]]] = {}
    visual_store = VisualFeatureStore(settings.visual_features_file, settings.layer2_visual)

    hid_to_hnum: dict[tuple[str, str], int] = {
        (rid, str(info["horse_id"])): hn for rid, hmap in horse_info_by_race.items() for hn, info in hmap.items()
    }
    for row in pred_l3[["race_id", "horse_id", "race_date", "l3_base_win_prob", "l3_base_place_prob"]].itertuples(
        index=False
    ):
        rid = str(row.race_id)
        hid = str(row.horse_id)
        hn = hid_to_hnum.get((rid, hid))
        if hn is None:
            continue
        l3_probs_by_race.setdefault(rid, {})[hn] = (float(row.l3_base_win_prob), float(row.l3_base_place_prob))
        visual_notes_by_race.setdefault(rid, {})[hn] = visual_store.get_active_note_summary(hid, str(row.race_date))

    snapshot = SimulationSnapshot(
        dates=target_dates,
        created_at=utc_now_iso(),
        race_meta=race_meta,
        l3_probs_by_race=l3_probs_by_race,
        horse_info_by_race=horse_info_by_race,
        sim_results=sim_results,
        visual_notes_by_race=visual_notes_by_race,
    )
    snap_path = settings.models_dir_path / "latest_sim_snapshot.pkl"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    with snap_path.open("wb") as f:
        pickle.dump(snapshot, f)

    # 8. 最新オッズ読込 → 互換JSON出力
    odds_map = _load_latest_odds_for_races(db, target_race_ids)
    preds_payload, win5_payload = _compose_outputs_from_snapshot(
        snapshot=snapshot,
        odds_map=odds_map,
        box_ev_threshold=box_ev_threshold,
        wide_ev_threshold=wide_ev_threshold,
    )

    out_dir = output_dir or settings.docs_dir_path
    pred_path, win5_path = export_compatible_json(preds_payload, win5_payload, output_dir=out_dir)

    buy_count = sum(1 for r in preds_payload["races"] if r["action"] == "BUY")
    return {
        "dates": target_dates,
        "total_races": len(preds_payload["races"]),
        "buy_races": buy_count,
        "skip_races": len(preds_payload["races"]) - buy_count,
        "win5_target_date": win5_payload["target_date"],
        "win5_legs": len(win5_payload["legs"]),
        "predictions_path": str(pred_path),
        "win5_path": str(win5_path),
        "snapshot_path": str(snap_path),
    }


def refresh_live_odds_and_recompute(
    settings: Settings,
    box_ev_threshold: float = 1.80,
    wide_ev_threshold: float = 1.25,
    output_dir: Optional[Path] = None,
    skip_network: bool = False,
    repo: Optional[DatabaseRepository] = None,
) -> dict[str, Any]:
    """発走前の最新オッズのみを再取得し、キャッシュ済みMC試走確率から EV・BUY/SKIP・互換JSONを数秒で最新化する。"""
    db = repo or DatabaseRepository(settings.db_file)
    snap_path = settings.models_dir_path / "latest_sim_snapshot.pkl"
    if not snap_path.exists():
        raise FileNotFoundError(
            f"MC試走スナップショットが見つかりません: {snap_path}\n"
            "先に `jemi predict --date YYYY-MM-DD` を実行してください。"
        )

    with snap_path.open("rb") as f:
        snapshot: SimulationSnapshot = pickle.load(f)

    race_ids = list(snapshot.sim_results.keys())
    network_reqs = 0
    if not skip_network:
        collector = NetkeibaCollector(settings, repo=db)
        for rid in race_ids:
            is_fin = bool(snapshot.race_meta[rid].get("is_finished", 0))
            try:
                collector.collect_race_odds(
                    race_id=rid,
                    bet_types=("tansho", "fukusho", "umaren", "wide", "sanrenpuku"),
                    is_final=is_fin,
                    force_refresh=True,
                )
            except Exception as exc:
                logger.warning("最新オッズ再取得スキップ %s: %s", rid, exc)
        network_reqs = collector.client.stats.network_requests

    odds_map = _load_latest_odds_for_races(db, race_ids)
    preds_payload, win5_payload = _compose_outputs_from_snapshot(
        snapshot=snapshot,
        odds_map=odds_map,
        box_ev_threshold=box_ev_threshold,
        wide_ev_threshold=wide_ev_threshold,
    )
    out_dir = output_dir or settings.docs_dir_path
    pred_path, win5_path = export_compatible_json(preds_payload, win5_payload, output_dir=out_dir)

    buy_count = sum(1 for r in preds_payload["races"] if r["action"] == "BUY")
    return {
        "dates": snapshot.dates,
        "total_races": len(preds_payload["races"]),
        "buy_races": buy_count,
        "skip_races": len(preds_payload["races"]) - buy_count,
        "network_requests": network_reqs,
        "predictions_path": str(pred_path),
        "win5_path": str(win5_path),
    }
