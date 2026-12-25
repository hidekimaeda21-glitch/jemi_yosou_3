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


def test_parse_japanese_yen() -> None:
    from jemi_yosou.scraper.result_parser import parse_japanese_yen

    assert parse_japanese_yen("620万1500円") == 6_201_500
    assert parse_japanese_yen("11万9790円") == 119_790
    assert parse_japanese_yen("1億234万5600円") == 102_345_600
    assert parse_japanese_yen("54,320円") == 54_320
    assert parse_japanese_yen("6億5372万2500円") == 653_722_500
    assert parse_japanese_yen("-円") is None
    assert parse_japanese_yen("0円") is None
    assert parse_japanese_yen("") is None


def test_parse_win5_result_single_dead_heat_carryover_and_pending() -> None:
    from jemi_yosou.scraper.result_parser import parse_win5_result

    single_html = """
    <html><body>
      <table class="RaceCommon_Table Win5_Table">
        <tbody>
          <tr>
            <th>的中馬番</th>
            <td>
              <div class="Win5_UmabanWrap fc">
                <ul>
                  <li class="w5">1</li><li class="w5">15</li><li class="w5">8</li>
                  <li class="w5">16</li><li class="w5">13</li>
                </ul>
              </div>
            </td>
          </tr>
          <tr class="Result"><th>払戻金</th><td>620万1500円</td></tr>
          <tr class="Result"><th>的中票数</th><td>82票</td></tr>
        </tbody>
      </table>
      <table class="win5raceresult2">
        <tr>
          <td><a href="../race/result.html?race_id=202606050610">中山10R</a></td>
          <td><a href="../race/result.html?race_id=202609050610">阪神10R</a></td>
          <td><a href="../race/result.html?race_id=202607040611">中京11R</a></td>
          <td><a href="../race/result.html?race_id=202606050611">中山11R</a></td>
          <td><a href="../race/result.html?race_id=202609050611">阪神11R</a></td>
        </tr>
      </table>
    </body></html>
    """
    r1 = parse_win5_result(single_html, "2026-12-20")
    assert r1["is_finished"] is True
    assert r1["is_carryover"] is False
    assert r1["is_canceled"] is False
    assert len(r1["leg_race_ids"]) == 5
    # レース順のまま保存されること（ソートされないこと）
    assert r1["payouts"] == [
        {"bet_type": "win5", "combination": "1-15-8-16-13", "payout_yen": 6_201_500, "popularity": None}
    ]

    dead_heat_html = """
    <html><body>
      <table class="Win5_Table">
        <tr>
          <th>的中馬番</th>
          <td>
            <div class="Win5_UmabanWrap">
              <ul><li>1</li><li>2</li><li>3</li><li>4</li><li>5</li></ul>
              <ul><li>1</li><li>2</li><li>3</li><li>4</li><li>6</li></ul>
            </div>
          </td>
        </tr>
        <tr class="Result"><th>払戻金</th><td>120万500円<br/>85万100円</td></tr>
      </table>
    </body></html>
    """
    r2 = parse_win5_result(dead_heat_html, "2026-12-27")
    assert len(r2["payouts"]) == 2
    assert r2["payouts"][0]["combination"] == "1-2-3-4-5"
    assert r2["payouts"][0]["payout_yen"] == 1_200_500
    assert r2["payouts"][1]["combination"] == "1-2-3-4-6"
    assert r2["payouts"][1]["payout_yen"] == 850_100

    carryover_html = """
    <html><body>
      <table class="Win5_Table">
        <tr class="Result"><th>払戻金</th><td>-円</td></tr>
        <tr class="Result"><th>的中票数</th><td>0票</td></tr>
        <tr><th>備考</th><td>キャリーオーバー発生</td></tr>
      </table>
    </body></html>
    """
    r3 = parse_win5_result(carryover_html, "2026-11-01")
    assert r3["is_carryover"] is True
    assert r3["is_finished"] is True
    assert r3["payouts"] == []

    pending_html = """
    <html><body>
      <table class="Win5_Table">
        <tr><th>発売票数</th><td>-票</td><th>発売金額</th><td>-円</td></tr>
      </table>
    </body></html>
    """
    r4 = parse_win5_result(pending_html, "2026-12-27")
    assert r4["is_finished"] is False
    assert r4["is_carryover"] is False
    assert r4["is_canceled"] is False
    assert r4["payouts"] == []


def test_parse_race_result_and_list_canceled_vs_single_horse_pulled_up() -> None:
    from jemi_yosou.scraper.race_list_parser import parse_race_list_sub
    from jemi_yosou.scraper.result_parser import parse_race_result

    canceled_result_html = """
    <html>
      <head><title>雪のため開催中止 | 2026年02月08日 東京11R</title></head>
      <body>
        <div class="RaceName">テストステークス</div>
        <div class="RaceData01">15:45発走 / 芝1600m (左) / 天候:雪 / 馬場:重</div>
        <p class="Notice">降雪の影響により開催中止となりました。</p>
      </body>
    </html>
    """
    c_res = parse_race_result(canceled_result_html, "202605010411", race_date="2026-02-08")
    assert c_res["race"]["is_finished"] == 0
    assert c_res["race"]["race_status"] == "CANCELED"

    # 通常レースで1頭だけ「中止」になっても race_status は FINISHED のまま（誤検知禁止）
    normal_with_dnf_html = """
    <html>
      <body>
        <div class="RaceName">通常テストS</div>
        <div class="RaceData01">15:35発走 / 芝2000m (右) / 天候:晴 / 馬場:良</div>
        <table id="All_Result_Table"><tbody>
          <tr>
            <td>1</td><td>1</td><td>1</td><td><a href="/horse/2023000001">勝馬</a></td>
            <td>牡3</td><td>57.0</td><td><a href="/jockey/01001">武豊</a></td>
            <td>1:59.0</td><td></td><td>1</td><td>2.0</td><td>34.5</td><td>2-2</td>
          </tr>
          <tr>
            <td>中止</td><td>2</td><td>2</td><td><a href="/horse/2023000002">中止馬</a></td>
            <td>牡3</td><td>57.0</td><td><a href="/jockey/01002">川田</a></td>
            <td></td><td></td><td>5</td><td>12.0</td><td></td><td></td>
          </tr>
        </tbody></table>
      </body>
    </html>
    """
    n_res = parse_race_result(normal_with_dnf_html, "202606050411", race_date="2026-12-13")
    assert n_res["race"]["is_finished"] == 1
    assert n_res["race"]["race_status"] == "FINISHED"

    list_html = """
    <div class="RaceList_DataList">
      <li class="RaceList_DataItem">
        <a href="../race/shutuba.html?race_id=202605010411">
          <div class="Race_Num">11R</div>
          <span class="ItemTitle">雪テストS</span>
          <span class="RaceList_Itemtime">開催中止</span>
        </a>
      </li>
      <li class="RaceList_DataItem">
        <a href="../race/shutuba.html?race_id=202605010412">
          <div class="Race_Num">12R</div>
          <span class="ItemTitle">中止記念</span>
          <span class="RaceList_Itemtime">16:10</span>
        </a>
      </li>
    </div>
    """
    items = parse_race_list_sub(list_html, "2026-02-08")
    assert len(items) == 2
    by_id = {it.race_id: it for it in items}
    assert by_id["202605010411"].is_canceled is True
    assert by_id["202605010412"].is_canceled is False  # レース名のみの語句は誤検知しない
