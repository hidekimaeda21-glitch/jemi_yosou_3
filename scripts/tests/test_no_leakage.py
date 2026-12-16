"""未来リークゼロ証明（未来改変不変性テスト）＆オラクル物理隔離ASTテスト＆VIF監査テスト。"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from jemi_yosou.backtest.audit import compute_multicollinearity_audit
from jemi_yosou.config import load_settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.features.layer1_intrinsic import OrthogonalFeatureBuilder
from jemi_yosou.testing.oracle_replay import build_oracle_replay_payloads, export_oracle_replay


def _seed_three_races(repo: DatabaseRepository, future_tampered: bool = False) -> None:
    """3つの時系列レース（過去・対象・未来）を投入する。"""
    races = [
        ("202605010111", "2026-01-10", "東京", 11, "過去S", "turf", 1600, "良", "3勝", 5.0),
        ("202605020111", "2026-03-10", "東京", 11, "対象S", "turf", 1600, "良", "OP", 6.0),
        ("202605030111", "2026-05-10", "東京", 11, "未来S", "turf", 1600, "良", "G3", 7.5),
    ]
    for rid, rdate, venue, rnum, rname, surf, dist, tc, gc, clv in races:
        repo.upsert_race(
            {
                "race_id": rid,
                "race_date": rdate,
                "venue_code": "05",
                "venue_name": venue,
                "race_num": rnum,
                "race_name": rname,
                "surface": surf,
                "distance": dist,
                "track_condition": tc,
                "grade_class": gc,
                "class_level": clv,
                "field_size": 2,
                "is_win5_leg": 1,
                "is_finished": 1,
            }
        )

    # 過去レース（両ケース共通）
    repo.upsert_entries(
        "202605010111",
        [
            {
                "horse_num": 1,
                "frame_num": 1,
                "horse_id": "H001",
                "horse_name": "馬A",
                "sex": "牡",
                "age": 4,
                "weight_carried": 56.0,
                "jockey_id": "J1",
                "trainer_id": "T1",
                "horse_weight": 480,
                "weight_diff": 0,
                "finish_pos": 1,
                "finish_status": "OK",
                "finish_time_sec": 93.4,
                "last_3f": 33.8,
                "corner_positions": "3-3",
                "win_odds": 2.5,
            },
            {
                "horse_num": 2,
                "frame_num": 2,
                "horse_id": "H002",
                "horse_name": "馬B",
                "sex": "牝",
                "age": 4,
                "weight_carried": 54.0,
                "jockey_id": "J2",
                "trainer_id": "T2",
                "horse_weight": 450,
                "weight_diff": -2,
                "finish_pos": 4,
                "finish_status": "OK",
                "finish_time_sec": 94.6,
                "last_3f": 35.1,
                "corner_positions": "8-8",
                "win_odds": 12.0,
            },
        ],
    )

    # 対象レース（2026-03-10）：future_tampered=True 時は当日の確定着順・走破タイム・上がり3Fを大幅改ざん
    t_pos_a = 10 if future_tampered else 1
    t_time_a = 99.9 if future_tampered else 92.8
    t_l3f_a = 39.9 if future_tampered else 33.2
    repo.upsert_entries(
        "202605020111",
        [
            {
                "horse_num": 1,
                "frame_num": 1,
                "horse_id": "H001",
                "horse_name": "馬A",
                "sex": "牡",
                "age": 4,
                "weight_carried": 57.0,
                "jockey_id": "J1",
                "trainer_id": "T1",
                "horse_weight": 484,
                "weight_diff": 4,
                "finish_pos": t_pos_a,
                "finish_status": "OK",
                "finish_time_sec": t_time_a,
                "last_3f": t_l3f_a,
                "corner_positions": "2-2",
                "win_odds": 1.9,
            },
            {
                "horse_num": 2,
                "frame_num": 2,
                "horse_id": "H002",
                "horse_name": "馬B",
                "sex": "牝",
                "age": 4,
                "weight_carried": 55.0,
                "jockey_id": "J2",
                "trainer_id": "T2",
                "horse_weight": 452,
                "weight_diff": 2,
                "finish_pos": 2,
                "finish_status": "OK",
                "finish_time_sec": 93.1,
                "last_3f": 33.9,
                "corner_positions": "5-5",
                "win_odds": 8.5,
            },
        ],
    )
    repo.upsert_payouts(
        "202605020111",
        [
            {"bet_type": "tansho", "combination": "1", "payout_yen": 190, "popularity": 1},
            {"bet_type": "sanrenpuku", "combination": "1-2-3", "payout_yen": 2500, "popularity": 5},
        ],
    )

    # 未来レース（2026-05-10）：future_tampered=True 時は劇的改ざん
    f_time = 88.0 if future_tampered else 94.0
    f_pos = 1 if future_tampered else 12
    repo.upsert_entries(
        "202605030111",
        [
            {
                "horse_num": 1,
                "frame_num": 1,
                "horse_id": "H001",
                "horse_name": "馬A",
                "sex": "牡",
                "age": 4,
                "weight_carried": 57.0,
                "jockey_id": "J1",
                "trainer_id": "T1",
                "horse_weight": 484,
                "weight_diff": 0,
                "finish_pos": f_pos,
                "finish_status": "OK",
                "finish_time_sec": f_time,
                "last_3f": 31.5,
                "corner_positions": "1-1",
                "win_odds": 3.0,
            }
        ],
    )


def test_future_perturbation_invariance_proves_zero_leakage(tmp_path: Path) -> None:
    """未来および対象レース確定結果の改ざんに対して、対象日特徴量が完全不変（リーク0）であることを証明する。"""
    settings = load_settings()

    repo_clean = DatabaseRepository(tmp_path / "clean.db")
    _seed_three_races(repo_clean, future_tampered=False)
    df_clean, fcols = OrthogonalFeatureBuilder(settings, repo=repo_clean).build_dataset()

    repo_tampered = DatabaseRepository(tmp_path / "tampered.db")
    _seed_three_races(repo_tampered, future_tampered=True)
    df_tampered, _ = OrthogonalFeatureBuilder(settings, repo=repo_tampered).build_dataset()

    row_clean = df_clean[df_clean["race_id"] == "202605020111"].sort_values("horse_id")[fcols].reset_index(drop=True)
    row_tampered = (
        df_tampered[df_tampered["race_id"] == "202605020111"].sort_values("horse_id")[fcols].reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(row_clean, row_tampered, rtol=0, atol=1e-12)


def test_production_packages_never_import_oracle_testing_module() -> None:
    """AST解析により、本番系モジュールが testing / oracle_replay を一切インポートしていないことを保証する。"""
    src_root = Path(__file__).resolve().parents[1] / "src" / "jemi_yosou"
    protected_dirs = ["features", "models", "simulation", "backtest", "strategy", "scraper", "db"]

    violations: list[str] = []
    for d in protected_dirs:
        p = src_root / d
        if not p.exists():
            continue
        for py_file in p.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "jemi_yosou.testing" in alias.name or "oracle_replay" in alias.name:
                            violations.append(f"{py_file}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if "jemi_yosou.testing" in mod or "oracle_replay" in mod:
                        violations.append(f"{py_file}: from {mod} import ...")

    assert violations == [], f"本番モジュールからテスト専用オラクルへの参照を検知: {violations}"


def test_oracle_replay_is_clearly_tagged_and_isolated(tmp_path: Path) -> None:
    repo = DatabaseRepository(tmp_path / "oracle.db")
    _seed_three_races(repo, future_tampered=False)

    preds, win5 = build_oracle_replay_payloads(repo, "2026-03-10")
    assert preds["prediction_mode"] == "TEST_ORACLE_REPLAY"
    assert preds["is_production_prediction"] is False
    assert preds["races"][0]["action"] == "BUY"
    assert 1 in preds["races"][0]["box_numbers"]
    assert win5["is_production_prediction"] is False
    assert win5["presets"]["oracle_exact"]["selections"] == [[1]]

    pred_path, win5_path = export_oracle_replay(repo, "2026-03-10")
    assert pred_path.parent.name == "test_replay"
    assert pred_path.exists() and win5_path.exists()


def test_multicollinearity_audit_detects_duplicate_linear_feature() -> None:
    rng = np.random.default_rng(42)
    x1 = rng.normal(0, 1, 200)
    x2 = rng.normal(0, 1, 200)
    x3_dup = x1 * 2.0 + rng.normal(0, 0.01, 200)  # 意図的な多重共線性
    df = pd.DataFrame({"f1": x1, "f2": x2, "f3_dup": x3_dup})

    report = compute_multicollinearity_audit(df, ["f1", "f2", "f3_dup"])
    assert report.passed is False
    assert len(report.vif_errors) >= 2
    assert any(p["feature_a"] == "f1" and p["feature_b"] == "f3_dup" for p in report.high_correlation_pairs)
