"""Step 3 単体テスト：M-3（競馬場別基準タイム・JRA 7頭以下複勝定義）、M-2（4分割分離・beta_reversal=0）、
L-2（共通払戻ローダー・N+1解消プリロード）、M-4（来歴メタデータ・幽霊WFレコード防止）。"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jemi_yosou.backtest.metrics import normalize_race_probabilities
from jemi_yosou.config import load_settings
from jemi_yosou.db.repository import DatabaseRepository, normalize_combination_str
from jemi_yosou.export.performance_exporter import export_performance_history
from jemi_yosou.features.layer1_intrinsic import (
    OrthogonalFeatureBuilder,
    _RollingBaselineTracker,
    jra_place_cutoff,
)
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.models.lgbm_trainer import Layer3Trainer
from jemi_yosou.simulation.course_history import (
    CoursePaceHistoryAnalyzer,
    HorseReversalEvidenceExtractor,
)
from jemi_yosou.simulation.monte_carlo import Layer4MonteCarloSimulator, MonteCarloParams


def test_m3a_venue_aware_baseline_and_cache_invalidation() -> None:
    """競馬場別基準タイムが東京(速)・中山(遅)を分離補正し、add_observation時にキャッシュ更新されること。"""
    tr = _RollingBaselineTracker()
    # 東京芝2000mは平均118.0s、中山芝2000mは平均121.0s
    for i in range(15):
        tr.add_observation("turf", 2000, "良", 118.0 + (i % 3) * 0.2, 34.0, venue_name="東京")
        tr.add_observation("turf", 2000, "良", 121.0 + (i % 3) * 0.2, 35.8, venue_name="中山")

    # 同じ走破タイム 119.5s でも、東京では基準より遅く(<50)、中山では基準より速い(>50)
    si_tokyo = tr.speed_index("turf", 2000, "良", 119.5, venue_name="東京")
    si_nakayama = tr.speed_index("turf", 2000, "良", 119.5, venue_name="中山")
    assert si_tokyo is not None and si_nakayama is not None
    assert si_nakayama > si_tokyo + 10.0

    # 同じ上がり 34.9s でも、高速東京(<50)とタフ中山(>50)で偏差値が正しく分離される
    l3_tokyo = tr.last3f_zscore("turf", 2000, 34.9, venue_name="東京")
    l3_nakayama = tr.last3f_zscore("turf", 2000, 34.9, venue_name="中山")
    assert l3_tokyo is not None and l3_nakayama is not None
    assert l3_nakayama > l3_tokyo + 5.0

    # 観測追加で該当キーのキャッシュが無効化され、基準値が更新されること
    before_t = tr.speed_index("turf", 2000, "良", 119.5, venue_name="東京")
    for _ in range(20):
        tr.add_observation("turf", 2000, "良", 116.0, 33.2, venue_name="東京")
    after_t = tr.speed_index("turf", 2000, "良", 119.5, venue_name="東京")
    assert before_t is not None and after_t is not None
    assert after_t < before_t


def test_m3b_jra_place_definition_small_fields(tmp_path: Path) -> None:
    """7頭以下レースの複勝定義（8頭+→3着 / 5-7頭→2着 / <=4頭→1着）が全レイヤーで整合すること。"""
    assert jra_place_cutoff(None) == 3
    assert jra_place_cutoff(12) == 3
    assert jra_place_cutoff(8) == 3
    assert jra_place_cutoff(7) == 2
    assert jra_place_cutoff(5) == 2
    assert jra_place_cutoff(4) == 1
    assert jra_place_cutoff(2) == 1

    # 確率正規化（jra_place_rule=True）
    rids = np.array(["R7"] * 7 + ["R4"] * 4 + ["R8"] * 8)
    raw = np.ones(len(rids))
    norm = normalize_race_probabilities(raw, rids, target_sum=3.0, jra_place_rule=True)
    assert norm[rids == "R7"].sum() == pytest.approx(2.0, abs=1e-6)
    assert norm[rids == "R4"].sum() == pytest.approx(1.0, abs=1e-6)
    assert norm[rids == "R8"].sum() == pytest.approx(3.0, abs=1e-6)

    # Layer 4 MC（7頭と4頭）
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    sim = Layer4MonteCarloSimulator(guard=guard, n_trials=500, random_seed=42)
    for n, expected_sum in ((7, 2.0), (4, 1.0), (8, 3.0)):
        p = np.linspace(0.3, 0.05, n)
        p /= p.sum()
        df = pd.DataFrame(
            {
                "race_id": [f"R{n}"] * n,
                "horse_id": [f"H{i}" for i in range(n)],
                "l3_latent_ability": np.log(p),
                "l3_base_win_prob": p,
                "l3_base_place_prob": np.minimum(p * expected_sum, 0.9),
                "l4_frame_num": [(i % 8) + 1 for i in range(n)],
                "l4_horse_num": list(range(1, n + 1)),
                "l4_early_speed_index": np.linspace(0.1, 0.9, n),
                "l4_running_style": ["SASHI"] * n,
                "l4_field_size": [n] * n,
            }
        )
        res = sim.simulate_race(f"R{n}", "05", "turf", df)
        assert res.final_place_probs.sum() == pytest.approx(expected_sum, abs=1e-6)
        assert res.estimate_combo_prob("fukusho", [1]) == pytest.approx(
            float(np.mean(res.ranks_matrix[:, 0] <= int(expected_sum))), abs=1e-9
        )

    # Layer 1 build_dataset の target_place が7頭3着=0、4頭2着=0になること
    repo = DatabaseRepository(tmp_path / "small_field.db")
    repo.upsert_race(
        {
            "race_id": "202605010101",
            "race_date": "2026-06-01",
            "venue_code": "05",
            "venue_name": "東京",
            "race_num": 1,
            "race_name": "7頭戦",
            "surface": "turf",
            "distance": 1600,
            "track_condition": "良",
            "field_size": 7,
            "is_finished": 1,
        }
    )
    repo.upsert_entries(
        "202605010101",
        [
            {"horse_num": i, "frame_num": i, "horse_id": f"A{i}", "horse_name": f"馬A{i}",
             "finish_pos": i, "finish_status": "OK", "finish_time_sec": 94.0 + i * 0.2, "last_3f": 34.0}
            for i in range(1, 8)
        ],
    )
    repo.upsert_race(
        {
            "race_id": "202605010102",
            "race_date": "2026-06-02",
            "venue_code": "05",
            "venue_name": "東京",
            "race_num": 1,
            "race_name": "4頭戦",
            "surface": "turf",
            "distance": 1600,
            "track_condition": "良",
            "field_size": 4,
            "is_finished": 1,
        }
    )
    repo.upsert_entries(
        "202605010102",
        [
            {"horse_num": i, "frame_num": i, "horse_id": f"B{i}", "horse_name": f"馬B{i}",
             "finish_pos": i, "finish_status": "OK", "finish_time_sec": 94.0 + i * 0.2, "last_3f": 34.0}
            for i in range(1, 5)
        ],
    )
    built_df, _ = OrthogonalFeatureBuilder(settings, repo=repo).build_dataset()
    r7 = built_df[built_df["race_id"] == "202605010101"]
    r4 = built_df[built_df["race_id"] == "202605010102"]
    assert int(r7["target_place"].sum()) == 2
    assert int(r4["target_place"].sum()) == 1


def test_m2_four_way_temporal_split_and_beta_reversal_default() -> None:
    """12開催日以上の学習データで 4分割（train < cal < mc_val）に厳密分離され、beta_reversal=0.0であること。"""
    assert MonteCarloParams().beta_reversal == 0.0

    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    fcols = guard.features_by_layer("L1") + guard.features_by_layer("L2")
    rng = np.random.default_rng(123)
    rows = []
    start = date(2026, 1, 1)
    for d_idx in range(14):
        d_str = (start + timedelta(days=d_idx)).isoformat()
        for r_idx in range(3):
            rid = f"R{d_idx:02d}{r_idx}"
            for h_idx in range(8):
                feat_vals = {c: float(rng.normal()) for c in fcols}
                rows.append(
                    {
                        "race_id": rid,
                        "horse_id": f"H{d_idx}_{r_idx}_{h_idx}",
                        "race_date": d_str,
                        "target_win": 1 if h_idx == 0 else 0,
                        "target_place": 1 if h_idx < 3 else 0,
                        **feat_vals,
                    }
                )
    df = pd.DataFrame(rows)
    bundle = Layer3Trainer(settings, random_seed=42).fit_temporal(df, feature_cols=fcols)
    assert bundle.mc_val_date_range is not None
    assert bundle.train_date_range[1] < bundle.cal_date_range[0]
    assert bundle.cal_date_range[1] < bundle.mc_val_date_range[0]
    assert bundle.place_calibrator.jra_place_rule is True


def test_l2_shared_payout_loader_and_zero_n_plus_1_preload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """共通払戻ローダーの正規化・同着合算・WIN5順序保持と、course_historyのN+1解消を検証。"""
    assert normalize_combination_str("12=3-1") == "1-3-12"

    repo = DatabaseRepository(tmp_path / "l2.db")
    repo.upsert_race(
        {
            "race_id": "202605010111",
            "race_date": "2026-10-01",
            "venue_code": "05",
            "venue_name": "東京",
            "race_num": 11,
            "race_name": "テストR1",
            "surface": "turf",
            "distance": 1600,
            "track_condition": "良",
            "field_size": 10,
            "is_finished": 1,
        }
    )
    repo.upsert_entries(
        "202605010111",
        [
            {"horse_num": i, "frame_num": min(i, 8), "horse_id": f"H{i}", "horse_name": f"馬{i}",
             "finish_pos": i, "last_3f": 33.0 + i * 0.2, "corner_positions": "8-8-8", "win_odds": 20.0}
            for i in range(1, 6)
        ],
    )
    with repo.transaction() as conn:
        conn.executemany(
            "INSERT INTO payouts (race_id, bet_type, combination, payout_yen, updated_at) VALUES (?, ?, ?, ?, ?);",
            [
                ("202605010111", "wide", "5-1", 400, "2026-10-01T10:00:00Z"),
                ("202605010111", "wide", "1-5", 300, "2026-10-01T10:00:00Z"),
                ("202605010111", "win5", "9-2-7-1-5", 880000, "2026-10-01T10:00:00Z"),
            ],
        )

    loaded = repo.load_payouts_for_races(["202605010111"])
    assert loaded["202605010111"]["wide"]["1-5"] == 700
    assert loaded["202605010111"]["win5"]["9-2-7-1-5"] == 880000  # 順序保持

    # DB接続回数をカウントして、複数頭・複数回の問い合わせでも1回しか接続しないことを証明
    connect_calls = {"n": 0}
    orig_connect = repo.connect

    def _counting_connect():
        connect_calls["n"] += 1
        return orig_connect()

    monkeypatch.setattr(repo, "connect", _counting_connect)

    extractor = HorseReversalEvidenceExtractor(repo)
    for hid in ("H1", "H2", "H3", "H4", "H5"):
        ev = extractor.extract_for_horse(hid, "2026-10-10", "東京", "turf", 1600)
        assert ev.same_cond_fast3f_count >= (1 if hid in ("H1", "H2") else 0)
    assert connect_calls["n"] == 1

    # 対象日当日（リーク）は除外されること
    ev_same_day = extractor.extract_for_horse("H1", "2026-10-01", "東京", "turf", 1600)
    assert ev_same_day.same_cond_fast3f_count == 0
    assert connect_calls["n"] == 1

    connect_calls["n"] = 0
    analyzer = CoursePaceHistoryAnalyzer(repo)
    for d in ("2026-10-10", "2026-10-11", "2026-10-12"):
        pat = analyzer.analyze_course_pattern(d, "05", "東京", "turf", 1600, "良")
        assert pat.sample_races == 0 or pat.pattern_code in {"HIGH_PACE_ATTRITION", "SLOW_PACE_FRONT", "BALANCED"}
    assert connect_calls["n"] == 1


def test_m4_provenance_metadata_and_stale_backtest_cleanup(tmp_path: Path) -> None:
    """performance_history.json に来歴メタデータが付与され、旧WF幽霊レコードが掃除＆本番精算は保持されること。"""
    docs_dir = tmp_path / "docs"
    hist_dir = docs_dir / "history"
    hist_dir.mkdir(parents=True)

    # 旧WFレコード（2025-01-01）と既存本番レコード（2026-12-19）を仕込む
    (docs_dir / "performance_history.json").write_text(
        json.dumps(
            {
                "schema_version": "3.0",
                "daily_records": [
                    {
                        "date": "2025-01-01",
                        "category": "sanrenpuku_box5",
                        "buy_races": 9,
                        "hit_races": 0,
                        "stake_yen": 9000,
                        "return_yen": 0,
                        "source": "walk_forward_backtest",
                    },
                    {
                        "date": "2026-12-19",
                        "category": "wide_nagashi3",
                        "buy_races": 2,
                        "hit_races": 1,
                        "stake_yen": 1800,
                        "return_yen": 3600,
                        "source": "settled_live_prediction",
                        "archive_file": "history/predictions_2026-12-19.json",
                        "settled_race_ids": ["202606050511", "202606050512"],
                        "model_version": "3.1.0",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 新backtest_report.json（EV>=1.10採用）
    (docs_dir / "backtest_report.json").write_text(
        json.dumps(
            {
                "schema_version": "3.2",
                "model_version": "3.2.0",
                "walk_forward_summary": {
                    "dual_main_strategies": [
                        {"strategy": "wide_nagashi3_ev", "ev_threshold": 1.20},
                        {"strategy": "sanrenpuku_box5_ev_l3_place", "ev_threshold": 1.10},
                    ]
                },
                "strategy_matrix": [
                    {
                        "strategy": "sanrenpuku_box5_ev_l3_place",
                        "ev_threshold": 1.10,
                        "equity_curve": [
                            {
                                "date": "2026-10-04",
                                "buy_races": 1,
                                "hit_races": 1,
                                "stake_yen": 1000,
                                "return_yen": 3200,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # 新規確定アーカイブ（2026-12-20）
    repo = DatabaseRepository(tmp_path / "m4.db")
    repo.upsert_race(
        {
            "race_id": "202606050611",
            "race_date": "2026-12-20",
            "venue_code": "06",
            "venue_name": "中山",
            "race_num": 11,
            "race_name": "テスト有馬",
            "surface": "turf",
            "distance": 2500,
            "is_finished": 1,
        }
    )
    repo.upsert_payouts(
        "202606050611",
        [{"bet_type": "sanrenpuku", "combination": "1-2-3", "payout_yen": 2800}],
    )
    (hist_dir / "predictions_2026-12-20.json").write_text(
        json.dumps(
            {
                "schema_version": "3.2",
                "model_version": "3.2.0",
                "is_production_prediction": True,
                "races": [
                    {
                        "race_id": "202606050611",
                        "race_date": "2026-12-20",
                        "action": "BUY",
                        "box_numbers": [1, 2, 3, 4, 5],
                        "optimal_bets": [],
                        "upset_bets": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    export_performance_history(docs_dir=docs_dir, repo=repo, model_version="3.2.0")
    out = json.loads((docs_dir / "performance_history.json").read_text(encoding="utf-8"))
    assert out["schema_version"] == "3.2"
    assert out["model_version"] == "3.2.0"

    rec_map = {(r["date"], r["category"]): r for r in out["daily_records"]}
    # 旧WF幽霊レコードが掃除されていること
    assert ("2025-01-01", "sanrenpuku_box5") not in rec_map
    # 既存本番レコードが保持されていること
    assert rec_map[("2026-12-19", "wide_nagashi3")]["return_yen"] == 3600
    # 新WFレコードに来歴メタデータが付与されていること
    wf_rec = rec_map[("2026-10-04", "sanrenpuku_box5")]
    assert wf_rec["archive_file"] == "backtest_report.json"
    assert wf_rec["model_version"] == "3.2.0"
    # 新本番精算レコードに archive_file / settled_race_ids / model_version が付与されていること
    live_rec = rec_map[("2026-12-20", "sanrenpuku_box5")]
    assert live_rec["archive_file"] == "history/predictions_2026-12-20.json"
    assert live_rec["settled_race_ids"] == ["202606050611"]
    assert live_rec["model_version"] == "3.2.0"
    assert live_rec["return_yen"] == 2800
