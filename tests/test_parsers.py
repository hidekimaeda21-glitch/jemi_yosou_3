"""netkeibaパーサー＆正規化ユーティリティのユニットテスト。"""

from __future__ import annotations

import json

import pytest

from jemi_yosou.scraper.constants import (
    infer_grade_class,
    normalize_combination,
    parse_horse_weight,
    parse_surface_distance_direction,
    parse_time_to_seconds,
)
from jemi_yosou.scraper.odds_parser import parse_jra_odds_json


def test_time_and_weight_parsing() -> None:
    assert parse_time_to_seconds("2:31.5") == pytest.approx(151.5)
    assert parse_time_to_seconds("58.2") == pytest.approx(58.2)
    assert parse_horse_weight("502(+2)") == (502, 2)
    assert parse_horse_weight("476(-4)") == (476, -4)
    assert parse_horse_weight("計不") == (None, None)


def test_surface_and_grade_parsing() -> None:
    assert parse_surface_distance_direction("芝2500m 右 A") == ("turf", 2500, "right")
    assert parse_surface_distance_direction("ダ1400m 左") == ("dirt", 1400, "left")
    assert infer_grade_class("有馬記念", "G1")[0] == "G1"
    assert infer_grade_class("サンクフルS", "3勝")[0] == "3勝"


def test_combination_normalization() -> None:
    assert normalize_combination("sanrenpuku", "10 4 9") == "4-9-10"
    assert normalize_combination("sanrentan", "4 10 9") == "4-10-9"
    assert normalize_combination("wide", "9 4") == "4-9"


def test_odds_json_parser() -> None:
    sample = json.dumps(
        {
            "status": "result",
            "data": {
                "odds": {
                    "1": {"04": ["3.8", "0.0", "3"]},
                    "2": {"04": ["1.5", "2.1", "3"]},
                    "7": {"040910": ["165.8", "0.0", "47"]},
                }
            },
        }
    )
    res = parse_jra_odds_json(sample, ("tansho", "fukusho", "sanrenpuku"))
    assert res["tansho"][0]["combination"] == "4"
    assert res["tansho"][0]["odds"] == pytest.approx(3.8)
    assert res["fukusho"][0]["odds_max"] == pytest.approx(2.1)
    assert res["sanrenpuku"][0]["combination"] == "4-9-10"
    assert res["sanrenpuku"][0]["odds"] == pytest.approx(165.8)
