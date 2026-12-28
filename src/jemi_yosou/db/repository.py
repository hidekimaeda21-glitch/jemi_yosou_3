"""SQLite リポジトリ（WALモード・トランザクション管理・リーク防止クエリ）。"""

from __future__ import annotations

import gzip
import re
import shutil
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseRepository:
    """netkeiba由来の全レース・出走・払戻・オッズデータを管理するSQLiteリポジトリ。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.transaction() as conn:
            conn.executescript(schema_sql)
            # 既存DB向け冪等マイグレーション：start_time / race_status / ラップ4カラムがなければ追加
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(races);").fetchall()}
            if "start_time" not in cols:
                conn.execute("ALTER TABLE races ADD COLUMN start_time TEXT;")
            if "race_status" not in cols:
                conn.execute("ALTER TABLE races ADD COLUMN race_status TEXT NOT NULL DEFAULT 'UPCOMING';")
            for col_name, col_type in (
                ("first_3f_sec", "REAL"),
                ("last_3f_sec", "REAL"),
                ("pace_diff_sec", "REAL"),
                ("pace_label", "TEXT"),
            ):
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE races ADD COLUMN {col_name} {col_type};")
            conn.execute(
                "UPDATE races SET race_status = 'FINISHED' WHERE is_finished = 1 AND race_status = 'UPCOMING';"
            )
            # 既存DB向け冪等マイグレーション：horses.pedigree_fetched_at カラムとインデックス
            horse_cols = {r["name"] for r in conn.execute("PRAGMA table_info(horses);").fetchall()}
            if "pedigree_fetched_at" not in horse_cols:
                conn.execute("ALTER TABLE horses ADD COLUMN pedigree_fetched_at TEXT;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_horses_pedigree_fetched ON horses(pedigree_fetched_at);"
            )

    # ------------------------------------------------------------------
    # Upsert 系メソッド
    # ------------------------------------------------------------------
    def upsert_race(self, race: dict[str, Any]) -> None:
        now = utc_now_iso()
        sql = """
        INSERT INTO races (
            race_id, race_date, venue_code, venue_name, race_num, race_name,
            start_time, surface, distance, direction, weather, track_condition,
            grade_class, class_level, field_size,
            first_3f_sec, last_3f_sec, pace_diff_sec, pace_label,
            is_win5_leg, is_finished, race_status, source_url, updated_at
        ) VALUES (
            :race_id, :race_date, :venue_code, :venue_name, :race_num, :race_name,
            :start_time, :surface, :distance, :direction, :weather, :track_condition,
            :grade_class, :class_level, :field_size,
            :first_3f_sec, :last_3f_sec, :pace_diff_sec, :pace_label,
            :is_win5_leg, :is_finished, :race_status, :source_url, :updated_at
        )
        ON CONFLICT(race_id) DO UPDATE SET
            race_date = COALESCE(excluded.race_date, races.race_date),
            venue_code = COALESCE(excluded.venue_code, races.venue_code),
            venue_name = COALESCE(excluded.venue_name, races.venue_name),
            race_num = COALESCE(excluded.race_num, races.race_num),
            race_name = COALESCE(excluded.race_name, races.race_name),
            start_time = COALESCE(excluded.start_time, races.start_time),
            surface = COALESCE(excluded.surface, races.surface),
            distance = COALESCE(excluded.distance, races.distance),
            direction = COALESCE(excluded.direction, races.direction),
            weather = COALESCE(excluded.weather, races.weather),
            track_condition = COALESCE(excluded.track_condition, races.track_condition),
            grade_class = COALESCE(excluded.grade_class, races.grade_class),
            class_level = COALESCE(excluded.class_level, races.class_level),
            field_size = COALESCE(excluded.field_size, races.field_size),
            first_3f_sec = COALESCE(excluded.first_3f_sec, races.first_3f_sec),
            last_3f_sec = COALESCE(excluded.last_3f_sec, races.last_3f_sec),
            pace_diff_sec = COALESCE(excluded.pace_diff_sec, races.pace_diff_sec),
            pace_label = COALESCE(excluded.pace_label, races.pace_label),
            is_win5_leg = MAX(races.is_win5_leg, excluded.is_win5_leg),
            is_finished = MAX(races.is_finished, excluded.is_finished),
            race_status = CASE
                WHEN MAX(races.is_finished, excluded.is_finished) = 1 THEN 'FINISHED'
                WHEN excluded.race_status = 'CANCELED' THEN 'CANCELED'
                ELSE races.race_status
            END,
            source_url = COALESCE(excluded.source_url, races.source_url),
            updated_at = excluded.updated_at;
        """
        is_fin = int(race.get("is_finished", 0))
        status = "FINISHED" if is_fin == 1 else str(race.get("race_status") or "UPCOMING")
        payload = {
            "race_id": race["race_id"],
            "race_date": race["race_date"],
            "venue_code": race.get("venue_code", race["race_id"][4:6]),
            "venue_name": race.get("venue_name", ""),
            "race_num": int(race.get("race_num", int(race["race_id"][10:12]))),
            "race_name": race.get("race_name", ""),
            "start_time": race.get("start_time"),
            "surface": race.get("surface", "unknown"),
            "distance": race.get("distance"),
            "direction": race.get("direction"),
            "weather": race.get("weather"),
            "track_condition": race.get("track_condition"),
            "grade_class": race.get("grade_class"),
            "class_level": race.get("class_level"),
            "field_size": race.get("field_size"),
            "first_3f_sec": race.get("first_3f_sec"),
            "last_3f_sec": race.get("last_3f_sec"),
            "pace_diff_sec": race.get("pace_diff_sec"),
            "pace_label": race.get("pace_label"),
            "is_win5_leg": int(race.get("is_win5_leg", 0)),
            "is_finished": is_fin,
            "race_status": status,
            "source_url": race.get("source_url"),
            "updated_at": now,
        }
        with self.transaction() as conn:
            conn.execute(sql, payload)

    def upsert_entries(self, race_id: str, entries: Iterable[dict[str, Any]]) -> int:
        now = utc_now_iso()
        sql_entry = """
        INSERT INTO race_entries (
            race_id, horse_num, frame_num, horse_id, horse_name,
            sex, age, weight_carried, jockey_id, jockey_name,
            trainer_id, trainer_name, horse_weight, weight_diff,
            finish_pos, finish_status, finish_time_sec, margin,
            last_3f, corner_positions, win_odds, popularity,
            prize_man_yen, updated_at
        ) VALUES (
            :race_id, :horse_num, :frame_num, :horse_id, :horse_name,
            :sex, :age, :weight_carried, :jockey_id, :jockey_name,
            :trainer_id, :trainer_name, :horse_weight, :weight_diff,
            :finish_pos, :finish_status, :finish_time_sec, :margin,
            :last_3f, :corner_positions, :win_odds, :popularity,
            :prize_man_yen, :updated_at
        )
        ON CONFLICT(race_id, horse_num) DO UPDATE SET
            frame_num = COALESCE(excluded.frame_num, race_entries.frame_num),
            horse_id = COALESCE(excluded.horse_id, race_entries.horse_id),
            horse_name = COALESCE(excluded.horse_name, race_entries.horse_name),
            sex = COALESCE(excluded.sex, race_entries.sex),
            age = COALESCE(excluded.age, race_entries.age),
            weight_carried = COALESCE(excluded.weight_carried, race_entries.weight_carried),
            jockey_id = COALESCE(excluded.jockey_id, race_entries.jockey_id),
            jockey_name = COALESCE(excluded.jockey_name, race_entries.jockey_name),
            trainer_id = COALESCE(excluded.trainer_id, race_entries.trainer_id),
            trainer_name = COALESCE(excluded.trainer_name, race_entries.trainer_name),
            horse_weight = COALESCE(excluded.horse_weight, race_entries.horse_weight),
            weight_diff = COALESCE(excluded.weight_diff, race_entries.weight_diff),
            finish_pos = COALESCE(excluded.finish_pos, race_entries.finish_pos),
            finish_status = COALESCE(excluded.finish_status, race_entries.finish_status),
            finish_time_sec = COALESCE(excluded.finish_time_sec, race_entries.finish_time_sec),
            margin = COALESCE(excluded.margin, race_entries.margin),
            last_3f = COALESCE(excluded.last_3f, race_entries.last_3f),
            corner_positions = COALESCE(excluded.corner_positions, race_entries.corner_positions),
            win_odds = COALESCE(excluded.win_odds, race_entries.win_odds),
            popularity = COALESCE(excluded.popularity, race_entries.popularity),
            prize_man_yen = COALESCE(excluded.prize_man_yen, race_entries.prize_man_yen),
            updated_at = excluded.updated_at;
        """
        sql_horse = """
        INSERT INTO horses (horse_id, horse_name, sex, updated_at)
        VALUES (:horse_id, :horse_name, :sex, :updated_at)
        ON CONFLICT(horse_id) DO UPDATE SET
            horse_name = COALESCE(excluded.horse_name, horses.horse_name),
            sex = COALESCE(excluded.sex, horses.sex),
            updated_at = excluded.updated_at;
        """
        count = 0
        with self.transaction() as conn:
            for e in entries:
                row = {
                    "race_id": race_id,
                    "horse_num": int(e["horse_num"]),
                    "frame_num": e.get("frame_num"),
                    "horse_id": str(e["horse_id"]),
                    "horse_name": e.get("horse_name", ""),
                    "sex": e.get("sex"),
                    "age": e.get("age"),
                    "weight_carried": e.get("weight_carried"),
                    "jockey_id": e.get("jockey_id"),
                    "jockey_name": e.get("jockey_name"),
                    "trainer_id": e.get("trainer_id"),
                    "trainer_name": e.get("trainer_name"),
                    "horse_weight": e.get("horse_weight"),
                    "weight_diff": e.get("weight_diff"),
                    "finish_pos": e.get("finish_pos"),
                    "finish_status": e.get("finish_status"),
                    "finish_time_sec": e.get("finish_time_sec"),
                    "margin": e.get("margin"),
                    "last_3f": e.get("last_3f"),
                    "corner_positions": e.get("corner_positions"),
                    "win_odds": e.get("win_odds"),
                    "popularity": e.get("popularity"),
                    "prize_man_yen": e.get("prize_man_yen"),
                    "updated_at": now,
                }
                conn.execute(
                    sql_horse,
                    {
                        "horse_id": row["horse_id"],
                        "horse_name": row["horse_name"],
                        "sex": row["sex"],
                        "updated_at": now,
                    },
                )
                conn.execute(sql_entry, row)
                count += 1
        return count

    def update_raceday_conditions(
        self,
        race_id: str,
        track_condition: Optional[str] = None,
        weather: Optional[str] = None,
        entry_updates: Optional[Iterable[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """未確定レースのみ、当日馬場状態・天候・当日馬体重・取消状態を安全差分更新する。

        確定済み（is_finished=1）レースおよび未登録レースは一切書き換えない。
        馬体重が None（未発表）の場合は既存の有効値を絶対に上書きしない。
        """
        now = utc_now_iso()
        track_changed = False
        weather_changed = False
        weights_updated = 0
        scratched_updated = 0

        with self.transaction() as conn:
            race_row = conn.execute(
                "SELECT is_finished, track_condition, weather FROM races WHERE race_id = ?;",
                (race_id,),
            ).fetchone()
            if race_row is None or int(race_row["is_finished"] or 0) == 1:
                return {
                    "skipped_finished": True,
                    "track_condition_changed": False,
                    "weather_changed": False,
                    "weights_updated": 0,
                    "scratched_updated": 0,
                    "has_changes": False,
                }

            old_tc = str(race_row["track_condition"] or "").strip()
            new_tc = str(track_condition or "").strip()
            old_w = str(race_row["weather"] or "").strip()
            new_w = str(weather or "").strip()

            set_parts: list[str] = []
            params: list[Any] = []
            if new_tc and new_tc != old_tc:
                set_parts.append("track_condition = ?")
                params.append(new_tc)
                track_changed = True
            if new_w and new_w != old_w:
                set_parts.append("weather = ?")
                params.append(new_w)
                weather_changed = True
            if set_parts:
                set_parts.append("updated_at = ?")
                params.append(now)
                params.append(race_id)
                conn.execute(
                    f"UPDATE races SET {', '.join(set_parts)} WHERE race_id = ? AND is_finished = 0;",
                    params,
                )

            if entry_updates:
                for item in entry_updates:
                    hn = item.get("horse_num")
                    if hn is None:
                        continue
                    ent_row = conn.execute(
                        "SELECT horse_weight, weight_diff, finish_status FROM race_entries "
                        "WHERE race_id = ? AND horse_num = ?;",
                        (race_id, int(hn)),
                    ).fetchone()
                    if ent_row is None:
                        continue

                    e_sets: list[str] = []
                    e_params: list[Any] = []

                    new_hw = item.get("horse_weight")
                    new_wd = item.get("weight_diff")
                    if new_hw is not None:
                        hw_int = int(new_hw)
                        wd_int = int(new_wd) if new_wd is not None else None
                        old_hw = ent_row["horse_weight"]
                        old_wd = ent_row["weight_diff"]
                        if old_hw != hw_int or (wd_int is not None and old_wd != wd_int):
                            e_sets.append("horse_weight = ?")
                            e_params.append(hw_int)
                            if wd_int is not None:
                                e_sets.append("weight_diff = ?")
                                e_params.append(wd_int)
                            weights_updated += 1

                    new_fs = str(item.get("finish_status") or "").strip()
                    old_fs = str(ent_row["finish_status"] or "").strip()
                    if new_fs in {"取消", "除外"} and old_fs != new_fs:
                        e_sets.append("finish_status = ?")
                        e_params.append(new_fs)
                        scratched_updated += 1

                    if e_sets:
                        e_sets.append("updated_at = ?")
                        e_params.append(now)
                        e_params.extend([race_id, int(hn)])
                        conn.execute(
                            f"UPDATE race_entries SET {', '.join(e_sets)} WHERE race_id = ? AND horse_num = ?;",
                            e_params,
                        )

        return {
            "skipped_finished": False,
            "track_condition_changed": track_changed,
            "weather_changed": weather_changed,
            "weights_updated": weights_updated,
            "scratched_updated": scratched_updated,
            "has_changes": bool(track_changed or weights_updated > 0 or scratched_updated > 0),
        }

    def upsert_payouts(self, race_id: str, payouts: Iterable[dict[str, Any]]) -> int:
        now = utc_now_iso()
        sql = """
        INSERT INTO payouts (race_id, bet_type, combination, payout_yen, popularity, updated_at)
        VALUES (:race_id, :bet_type, :combination, :payout_yen, :popularity, :updated_at)
        ON CONFLICT(race_id, bet_type, combination) DO UPDATE SET
            payout_yen = excluded.payout_yen,
            popularity = COALESCE(excluded.popularity, payouts.popularity),
            updated_at = excluded.updated_at;
        """
        count = 0
        with self.transaction() as conn:
            for p in payouts:
                conn.execute(
                    sql,
                    {
                        "race_id": race_id,
                        "bet_type": p["bet_type"],
                        "combination": str(p["combination"]),
                        "payout_yen": int(p["payout_yen"]),
                        "popularity": p.get("popularity"),
                        "updated_at": now,
                    },
                )
                count += 1
        return count

    def upsert_horse_past_runs(self, horse_id: str, runs: Iterable[dict[str, Any]]) -> int:
        now = utc_now_iso()
        sql = """
        INSERT INTO horse_past_runs (
            horse_id, run_date, race_id, venue_name, race_name,
            surface, distance, track_condition, grade_class, field_size,
            frame_num, horse_num, finish_pos, finish_status, weight_carried,
            finish_time_sec, last_3f, corner_positions, horse_weight, weight_diff,
            win_odds, popularity, jockey_name, updated_at
        ) VALUES (
            :horse_id, :run_date, :race_id, :venue_name, :race_name,
            :surface, :distance, :track_condition, :grade_class, :field_size,
            :frame_num, :horse_num, :finish_pos, :finish_status, :weight_carried,
            :finish_time_sec, :last_3f, :corner_positions, :horse_weight, :weight_diff,
            :win_odds, :popularity, :jockey_name, :updated_at
        )
        ON CONFLICT(horse_id, run_date, race_name) DO UPDATE SET
            race_id = COALESCE(excluded.race_id, horse_past_runs.race_id),
            finish_pos = COALESCE(excluded.finish_pos, horse_past_runs.finish_pos),
            finish_time_sec = COALESCE(excluded.finish_time_sec, horse_past_runs.finish_time_sec),
            last_3f = COALESCE(excluded.last_3f, horse_past_runs.last_3f),
            corner_positions = COALESCE(excluded.corner_positions, horse_past_runs.corner_positions),
            updated_at = excluded.updated_at;
        """
        count = 0
        with self.transaction() as conn:
            for r in runs:
                conn.execute(
                    sql,
                    {
                        "horse_id": horse_id,
                        "run_date": r["run_date"],
                        "race_id": r.get("race_id"),
                        "venue_name": r.get("venue_name"),
                        "race_name": r.get("race_name", ""),
                        "surface": r.get("surface"),
                        "distance": r.get("distance"),
                        "track_condition": r.get("track_condition"),
                        "grade_class": r.get("grade_class"),
                        "field_size": r.get("field_size"),
                        "frame_num": r.get("frame_num"),
                        "horse_num": r.get("horse_num"),
                        "finish_pos": r.get("finish_pos"),
                        "finish_status": r.get("finish_status"),
                        "weight_carried": r.get("weight_carried"),
                        "finish_time_sec": r.get("finish_time_sec"),
                        "last_3f": r.get("last_3f"),
                        "corner_positions": r.get("corner_positions"),
                        "horse_weight": r.get("horse_weight"),
                        "weight_diff": r.get("weight_diff"),
                        "win_odds": r.get("win_odds"),
                        "popularity": r.get("popularity"),
                        "jockey_name": r.get("jockey_name"),
                        "updated_at": now,
                    },
                )
                count += 1
        return count

    def insert_odds_snapshots(
        self,
        race_id: str,
        bet_type: str,
        odds_rows: Iterable[dict[str, Any]],
        is_final: bool = False,
    ) -> int:
        now = utc_now_iso()
        sql = """
        INSERT INTO odds_snapshots (
            race_id, bet_type, combination, odds, odds_max, is_final, fetched_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?);
        """
        rows_list = list(odds_rows)
        count = 0
        with self.transaction() as conn:
            if is_final and rows_list:
                # 確定オッズはキャッシュ再処理時でも重複肥大化しないよう完全冪等にする
                conn.execute(
                    "DELETE FROM odds_snapshots WHERE race_id = ? AND bet_type = ? AND is_final = 1;",
                    (race_id, bet_type),
                )
            for o in rows_list:
                conn.execute(
                    sql,
                    (
                        race_id,
                        bet_type,
                        str(o["combination"]),
                        float(o["odds"]),
                        o.get("odds_max"),
                        int(is_final),
                        now,
                    ),
                )
                count += 1
        return count

    # ------------------------------------------------------------------
    # リーク防止付き時系列クエリ＆統計メソッド
    # ------------------------------------------------------------------
    def get_race_ids_by_date(self, race_date: str) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT race_id FROM races WHERE race_date = ? ORDER BY venue_code, race_num;",
                (race_date,),
            ).fetchall()
            return [r["race_id"] for r in rows]

    def get_horse_runs_strictly_before(self, horse_id: str, cutoff_race_date: str) -> list[dict[str, Any]]:
        """未来リーク完全防止：必ず cutoff_race_date より厳密に前（<）の過去走のみ返す。"""
        sql = """
        SELECT
            r.race_date AS run_date,
            r.race_id,
            r.venue_name,
            r.race_name,
            r.surface,
            r.distance,
            r.track_condition,
            r.grade_class,
            r.class_level,
            r.field_size,
            e.frame_num,
            e.horse_num,
            e.finish_pos,
            e.finish_status,
            e.weight_carried,
            e.finish_time_sec,
            e.last_3f,
            e.corner_positions,
            e.horse_weight,
            e.weight_diff,
            e.win_odds,
            e.popularity
        FROM race_entries e
        JOIN races r ON e.race_id = r.race_id
        WHERE e.horse_id = ?
          AND r.race_date < ?
          AND r.is_finished = 1
        ORDER BY r.race_date DESC;
        """
        with self.connect() as conn:
            rows = conn.execute(sql, (horse_id, cutoff_race_date)).fetchall()
            return [dict(r) for r in rows]

    def get_db_summary(self) -> dict[str, Any]:
        with self.connect() as conn:
            stats = {}
            for tbl in (
                "http_cache",
                "races",
                "race_entries",
                "horses",
                "horse_past_runs",
                "payouts",
                "odds_snapshots",
            ):
                stats[tbl] = conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0]
            date_range = conn.execute("SELECT MIN(race_date) AS min_d, MAX(race_date) AS max_d FROM races;").fetchone()
            stats["min_race_date"] = date_range["min_d"]
            stats["max_race_date"] = date_range["max_d"]
            return stats

    def has_finished_race(self, race_id: str) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT is_finished FROM races WHERE race_id = ?;",
                (race_id,),
            ).fetchone()
            return bool(row and row["is_finished"] == 1)

    def compact_http_cache(
        self,
        keep_days: int = 14,
        purge_finished_html: bool = True,
        purge_all_http_cache: bool = False,
        vacuum: bool = True,
    ) -> dict[str, Any]:
        """確定済みレースの生HTMLキャッシュや古いキャッシュを削除し、VACUUMでSQLiteを軽量化する。

        構造化データ（races / race_entries / horse_past_runs / payouts / odds_snapshots）は一切削除しない。
        """
        if self.db_path.exists():
            cconn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
            try:
                cconn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            finally:
                cconn.close()
        before_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        deleted_rows = 0

        with self.transaction() as conn:
            total_before = int(conn.execute("SELECT COUNT(*) FROM http_cache;").fetchone()[0])

            if purge_all_http_cache:
                conn.execute("DELETE FROM http_cache;")
            else:
                urls_to_delete: set[str] = set()
                if purge_finished_html:
                    finished_ids = {
                        str(r["race_id"])
                        for r in conn.execute("SELECT race_id FROM races WHERE is_finished = 1;").fetchall()
                    }
                    if finished_ids:
                        race_id_re = re.compile(r"race_id=(\d{12})")
                        cache_rows = conn.execute(
                            """
                            SELECT url, cache_type FROM http_cache
                            WHERE cache_type IN (
                                'race_result', 'shutuba_past', 'shutuba',
                                'odds_type1', 'odds_type4', 'odds_type5', 'odds_type7'
                            );
                            """
                        ).fetchall()
                        for row in cache_rows:
                            m = race_id_re.search(str(row["url"]))
                            if m and m.group(1) in finished_ids:
                                urls_to_delete.add(str(row["url"]))

                if urls_to_delete:
                    conn.executemany(
                        "DELETE FROM http_cache WHERE url = ?;",
                        [(u,) for u in urls_to_delete],
                    )

                if keep_days >= 0:
                    cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat()
                    conn.execute("DELETE FROM http_cache WHERE fetched_at < ?;", (cutoff_iso,))

            total_after = int(conn.execute("SELECT COUNT(*) FROM http_cache;").fetchone()[0])
            deleted_rows = max(0, total_before - total_after)

        # WALをチェックポイントして切り詰め、VACUUMで実ファイルサイズを縮小
        if vacuum:
            vconn = sqlite3.connect(str(self.db_path), timeout=60.0, isolation_level=None)
            try:
                vconn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                vconn.execute("VACUUM;")
                vconn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            finally:
                vconn.close()

        after_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "before_bytes": before_bytes,
            "after_bytes": after_bytes,
            "saved_bytes": max(0, before_bytes - after_bytes),
            "deleted_http_cache_rows": deleted_rows,
            "remaining_http_cache_rows": total_after,
        }

    def export_seed_gzip(
        self,
        output_path: Path,
        strip_http_cache: bool = True,
    ) -> dict[str, Any]:
        """GitHub Releases / Actions復元用の軽量シードDB（.db.gz）をオンラインバックアップから安全に生成する。"""
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "seed.db"
            src_conn = self.connect()
            dst_conn = sqlite3.connect(str(tmp_db))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
                src_conn.close()

            tmp_repo = DatabaseRepository(tmp_db)
            if strip_http_cache:
                tmp_repo.compact_http_cache(
                    keep_days=0,
                    purge_finished_html=True,
                    purge_all_http_cache=True,
                    vacuum=True,
                )
            else:
                vconn = sqlite3.connect(str(tmp_db), isolation_level=None)
                try:
                    vconn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    vconn.execute("VACUUM;")
                finally:
                    vconn.close()

            with tmp_repo.connect() as conn:
                fin_cnt = int(conn.execute("SELECT COUNT(*) FROM races WHERE is_finished = 1;").fetchone()[0])
                dr = conn.execute(
                    "SELECT MIN(race_date) AS mn, MAX(race_date) AS mx FROM races WHERE is_finished = 1;"
                ).fetchone()
                min_d, max_d = dr["mn"], dr["mx"]

            raw_bytes = tmp_db.stat().st_size
            with tmp_db.open("rb") as f_in, gzip.open(out_p, "wb", compresslevel=6) as f_out:
                shutil.copyfileobj(f_in, f_out)

        gzip_bytes = out_p.stat().st_size
        return {
            "output_path": str(out_p),
            "raw_bytes": raw_bytes,
            "gzip_bytes": gzip_bytes,
            "finished_races": fin_cnt,
            "min_race_date": min_d,
            "max_race_date": max_d,
        }

    def restore_seed_gzip(
        self,
        seed_path: Path,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """軽量シードDB（.db.gz）を検証のうえ安全に復元する（既存DBの方が件数が多ければoverwrite=False時は保護）。"""
        src_gz = Path(seed_path)
        if not src_gz.exists():
            raise FileNotFoundError(f"シードDBが見つかりません: {src_gz}")

        current_finished = 0
        if self.db_path.exists():
            try:
                with self.connect() as conn:
                    current_finished = int(
                        conn.execute("SELECT COUNT(*) FROM races WHERE is_finished = 1;").fetchone()[0]
                    )
            except sqlite3.Error:
                current_finished = 0

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "restored.db"
            with gzip.open(src_gz, "rb") as f_in, tmp_db.open("wb") as f_out:
                shutil.copyfileobj(f_in, f_out)

            check_conn = sqlite3.connect(str(tmp_db))
            try:
                seed_finished = int(
                    check_conn.execute("SELECT COUNT(*) FROM races WHERE is_finished = 1;").fetchone()[0]
                )
                dr = check_conn.execute(
                    "SELECT MIN(race_date), MAX(race_date) FROM races WHERE is_finished = 1;"
                ).fetchone()
                min_d, max_d = dr[0], dr[1]
            finally:
                check_conn.close()

            if not overwrite and current_finished >= seed_finished:
                return {
                    "restored": False,
                    "reason": f"既存DB({current_finished}R) >= シード({seed_finished}R) のため復元スキップ",
                    "finished_races": current_finished,
                    "min_race_date": min_d,
                    "max_race_date": max_d,
                }

            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{self.db_path}{suffix}")
                if sidecar.exists():
                    sidecar.unlink()
            shutil.copy2(tmp_db, self.db_path)

        self.initialize()
        return {
            "restored": True,
            "reason": f"シードDBから {seed_finished}R ({min_d}〜{max_d}) を復元しました",
            "finished_races": seed_finished,
            "min_race_date": min_d,
            "max_race_date": max_d,
        }

    def load_payouts_for_races(
        self,
        race_ids: list[str],
        normalize_combo: bool = True,
        chunk_size: int = 500,
    ) -> dict[str, dict[str, dict[str, int]]]:
        """指定レース群の確定払戻金をチャンク分割ロードする（同着合算・組番正規化・WIN5順序保持）。"""
        if not race_ids:
            return {}
        unique_ids = [str(rid) for rid in dict.fromkeys(race_ids) if str(rid)]
        if not unique_ids:
            return {}

        payouts_map: dict[str, dict[str, dict[str, int]]] = {}
        with self.connect() as conn:
            for start in range(0, len(unique_ids), chunk_size):
                chunk = unique_ids[start : start + chunk_size]
                ph = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"""
                    SELECT race_id, bet_type, combination, payout_yen
                    FROM payouts
                    WHERE race_id IN ({ph});
                    """,
                    chunk,
                ).fetchall()
                for r in rows:
                    rid_s = str(r["race_id"])
                    bt_s = str(r["bet_type"])
                    raw_combo = str(r["combination"])
                    combo = (
                        normalize_combination_str(raw_combo)
                        if (normalize_combo and bt_s != "win5")
                        else raw_combo.strip()
                    )
                    bt_dict = payouts_map.setdefault(rid_s, {}).setdefault(bt_s, {})
                    bt_dict[combo] = bt_dict.get(combo, 0) + int(r["payout_yen"])
        return payouts_map

    # ------------------------------------------------------------------
    # M-1: 血統・ラップカバレッジ・WIN5確認・バックフィルチェックポイント
    # ------------------------------------------------------------------
    def upsert_horse_pedigree(
        self,
        horse_id: str,
        sire: Optional[str],
        dam: Optional[str],
        damsire: Optional[str],
        birth_year: Optional[int] = None,
        horse_name: Optional[str] = None,
        sex: Optional[str] = None,
        mark_fetched: bool = True,
    ) -> None:
        """競走馬の血統・生年・補助プロフィールを安全に保存する（空文字で既存馬名を上書きしない）。"""
        now = utc_now_iso()
        fetched_at = now if mark_fetched else None
        clean_name = str(horse_name or "").strip()
        sql = """
        INSERT INTO horses (
            horse_id, horse_name, sex, birth_year, sire, dam, damsire, pedigree_fetched_at, updated_at
        ) VALUES (
            :horse_id, :horse_name, :sex, :birth_year, :sire, :dam, :damsire, :pedigree_fetched_at, :updated_at
        )
        ON CONFLICT(horse_id) DO UPDATE SET
            horse_name = CASE WHEN excluded.horse_name != '' THEN excluded.horse_name ELSE horses.horse_name END,
            sex = COALESCE(excluded.sex, horses.sex),
            birth_year = COALESCE(excluded.birth_year, horses.birth_year),
            sire = COALESCE(excluded.sire, horses.sire),
            dam = COALESCE(excluded.dam, horses.dam),
            damsire = COALESCE(excluded.damsire, horses.damsire),
            pedigree_fetched_at = COALESCE(excluded.pedigree_fetched_at, horses.pedigree_fetched_at),
            updated_at = excluded.updated_at;
        """
        with self.transaction() as conn:
            conn.execute(
                sql,
                {
                    "horse_id": str(horse_id),
                    "horse_name": clean_name,
                    "sex": sex,
                    "birth_year": birth_year,
                    "sire": sire,
                    "dam": dam,
                    "damsire": damsire,
                    "pedigree_fetched_at": fetched_at,
                    "updated_at": now,
                },
            )

    def list_horses_missing_pedigree(
        self,
        tier: str = "tier1",
        limit: Optional[int] = None,
        min_race_date: Optional[str] = None,
    ) -> list[str]:
        """血統未取得の競走馬ID一覧を優先度（tier1/tier2/all）順に返す。"""
        if tier not in {"tier1", "tier2", "all"}:
            raise ValueError(f"不正な tier 指定です: {tier}（tier1 / tier2 / all のいずれか）")

        params: list[Any] = []
        date_filter_sql = ""
        if min_race_date:
            date_filter_sql = " AND r.race_date >= ?"
            params.append(min_race_date)

        if tier == "tier1":
            sql = f"""
            SELECT h.horse_id
            FROM horses h
            JOIN race_entries e ON e.horse_id = h.horse_id
            JOIN races r ON r.race_id = e.race_id
            WHERE h.pedigree_fetched_at IS NULL
              AND h.horse_id NOT LIKE 'unknown_%'
              AND LENGTH(h.horse_id) >= 6
              AND r.race_num BETWEEN 9 AND 12
              {date_filter_sql}
            GROUP BY h.horse_id
            ORDER BY MAX(r.race_date) DESC, COUNT(*) DESC, h.horse_id ASC
            """
        elif tier == "tier2":
            sql = f"""
            SELECT h.horse_id
            FROM horses h
            JOIN race_entries e ON e.horse_id = h.horse_id
            JOIN races r ON r.race_id = e.race_id
            WHERE h.pedigree_fetched_at IS NULL
              AND h.horse_id NOT LIKE 'unknown_%'
              AND LENGTH(h.horse_id) >= 6
              {date_filter_sql}
            GROUP BY h.horse_id
            HAVING MAX(CASE WHEN r.race_num BETWEEN 9 AND 12 THEN 1 ELSE 0 END) = 0
            ORDER BY MAX(r.race_date) DESC, COUNT(*) DESC, h.horse_id ASC
            """
        else:
            sql = f"""
            SELECT h.horse_id
            FROM horses h
            LEFT JOIN race_entries e ON e.horse_id = h.horse_id
            LEFT JOIN races r ON r.race_id = e.race_id
            WHERE h.pedigree_fetched_at IS NULL
              AND h.horse_id NOT LIKE 'unknown_%'
              AND LENGTH(h.horse_id) >= 6
              {date_filter_sql}
            GROUP BY h.horse_id
            ORDER BY MAX(CASE WHEN r.race_num BETWEEN 9 AND 12 THEN 1 ELSE 0 END) DESC,
                     COALESCE(MAX(r.race_date), '') DESC,
                     COUNT(e.race_id) DESC,
                     h.horse_id ASC
            """

        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(0, int(limit)))

        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [str(r["horse_id"]) for r in rows]

    def get_pedigree_coverage(self) -> dict[str, Any]:
        """血統データの取得進捗（全体・Tier 1=9R〜12R出走馬）を返す。"""
        with self.connect() as conn:
            overall = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_horses,
                    SUM(CASE WHEN pedigree_fetched_at IS NOT NULL THEN 1 ELSE 0 END) AS fetched_horses,
                    SUM(CASE WHEN sire IS NOT NULL AND sire != '' THEN 1 ELSE 0 END) AS with_sire,
                    SUM(CASE WHEN damsire IS NOT NULL AND damsire != '' THEN 1 ELSE 0 END) AS with_damsire
                FROM horses
                WHERE horse_id NOT LIKE 'unknown_%' AND LENGTH(horse_id) >= 6;
                """
            ).fetchone()
            t1 = conn.execute(
                """
                SELECT
                    COUNT(DISTINCT h.horse_id) AS tier1_total,
                    COUNT(DISTINCT CASE WHEN h.pedigree_fetched_at IS NOT NULL THEN h.horse_id END) AS tier1_fetched
                FROM horses h
                JOIN race_entries e ON e.horse_id = h.horse_id
                JOIN races r ON r.race_id = e.race_id
                WHERE h.horse_id NOT LIKE 'unknown_%'
                  AND LENGTH(h.horse_id) >= 6
                  AND r.race_num BETWEEN 9 AND 12;
                """
            ).fetchone()

        t1_total = int(t1["tier1_total"] or 0)
        t1_fetched = int(t1["tier1_fetched"] or 0)
        return {
            "total_horses": int(overall["total_horses"] or 0),
            "fetched_horses": int(overall["fetched_horses"] or 0),
            "with_sire": int(overall["with_sire"] or 0),
            "with_damsire": int(overall["with_damsire"] or 0),
            "tier1_total": t1_total,
            "tier1_fetched": t1_fetched,
            "tier1_remaining": max(0, t1_total - t1_fetched),
        }

    def get_lap_coverage(self) -> dict[str, Any]:
        """確定レースの前後半3Fラップ・ペースラベル収録状況を返す。"""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS finished_races,
                    SUM(CASE WHEN first_3f_sec IS NOT NULL AND last_3f_sec IS NOT NULL THEN 1 ELSE 0 END)
                        AS races_with_lap,
                    SUM(CASE WHEN pace_label IS NOT NULL AND pace_label != '' THEN 1 ELSE 0 END)
                        AS races_with_pace_label
                FROM races
                WHERE is_finished = 1;
                """
            ).fetchone()
        return {
            "finished_races": int(row["finished_races"] or 0),
            "races_with_lap": int(row["races_with_lap"] or 0),
            "races_with_pace_label": int(row["races_with_pace_label"] or 0),
        }

    def has_win5_payout_for_date(self, race_date: str) -> bool:
        """指定開催日のWIN5確定払戻金が既にpayoutsテーブルへ保存済みか返す。"""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM payouts p
                JOIN races r ON r.race_id = p.race_id
                WHERE r.race_date = ? AND p.bet_type = 'win5'
                LIMIT 1;
                """,
                (race_date,),
            ).fetchone()
            return row is not None

    def upsert_checkpoint(
        self,
        task_key: str,
        task_type: str,
        status: str,
        scope_start: Optional[str] = None,
        scope_end: Optional[str] = None,
        processed_items: int = 0,
        total_items: int = 0,
        last_cursor: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        """バックフィル・血統収集タスクの進捗チェックポイントを保存・更新する。"""
        now = utc_now_iso()
        sql = """
        INSERT INTO backfill_checkpoints (
            task_key, task_type, scope_start, scope_end, status,
            processed_items, total_items, last_cursor, error_message, started_at, updated_at
        ) VALUES (
            :task_key, :task_type, :scope_start, :scope_end, :status,
            :processed_items, :total_items, :last_cursor, :error_message, :started_at, :updated_at
        )
        ON CONFLICT(task_key) DO UPDATE SET
            task_type = excluded.task_type,
            scope_start = COALESCE(excluded.scope_start, backfill_checkpoints.scope_start),
            scope_end = COALESCE(excluded.scope_end, backfill_checkpoints.scope_end),
            status = excluded.status,
            processed_items = excluded.processed_items,
            total_items = excluded.total_items,
            last_cursor = COALESCE(excluded.last_cursor, backfill_checkpoints.last_cursor),
            error_message = excluded.error_message,
            updated_at = excluded.updated_at;
        """
        with self.transaction() as conn:
            conn.execute(
                sql,
                {
                    "task_key": task_key,
                    "task_type": task_type,
                    "scope_start": scope_start,
                    "scope_end": scope_end,
                    "status": status,
                    "processed_items": int(processed_items),
                    "total_items": int(total_items),
                    "last_cursor": last_cursor,
                    "error_message": error_message,
                    "started_at": now,
                    "updated_at": now,
                },
            )

    def get_checkpoint(self, task_key: str) -> Optional[dict[str, Any]]:
        """指定タスクキーのチェックポイントを取得する。"""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM backfill_checkpoints WHERE task_key = ?;",
                (task_key,),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_checkpoints(self, task_type: Optional[str] = None) -> list[dict[str, Any]]:
        """チェックポイント一覧をタスクキー昇順で取得する。"""
        with self.connect() as conn:
            if task_type:
                rows = conn.execute(
                    "SELECT * FROM backfill_checkpoints WHERE task_type = ? ORDER BY task_key ASC;",
                    (task_type,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM backfill_checkpoints ORDER BY task_type ASC, task_key ASC;"
                ).fetchall()
            return [dict(r) for r in rows]

    def delete_checkpoint(self, task_key: Optional[str] = None, delete_all: bool = False) -> int:
        """指定タスクキー（または delete_all=True で全件）のチェックポイントを削除する。"""
        if not task_key and not delete_all:
            raise ValueError("task_key を指定するか delete_all=True を指定してください。")
        with self.transaction() as conn:
            if delete_all and not task_key:
                cur = conn.execute("DELETE FROM backfill_checkpoints;")
            else:
                cur = conn.execute("DELETE FROM backfill_checkpoints WHERE task_key = ?;", (str(task_key),))
            return int(cur.rowcount or 0)


def normalize_combination_str(combo: str) -> str:
    """組番文字列（例 '3-1-12' や '12=3'）を数値昇順ハイフン区切りへ正規化する。"""
    parts = [p.strip() for p in str(combo).replace("=", "-").split("-") if p.strip().isdigit()]
    if not parts:
        return str(combo).strip()
    return "-".join(str(x) for x in sorted(int(p) for p in parts))
