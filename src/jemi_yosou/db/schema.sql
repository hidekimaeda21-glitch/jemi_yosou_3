-- ジェミ予想3（Jemi Yosou Next）SQLite データベーススキーマ
-- PRAGMA foreign_keys = ON; / PRAGMA journal_mode = WAL; を接続時に有効化

-- 1. HTTPレスポンスキャッシュ（再取得防止・netkeibaサーバー負荷配慮）
CREATE TABLE IF NOT EXISTS http_cache (
    url TEXT PRIMARY KEY,
    cache_type TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    content_type TEXT,
    encoding TEXT,
    body_gzip BLOB NOT NULL,
    fetched_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_http_cache_type_fetched
    ON http_cache(cache_type, fetched_at);

-- 2. レースマスタ（開催日・会場・条件・確定状態）
CREATE TABLE IF NOT EXISTS races (
    race_id TEXT PRIMARY KEY,
    race_date TEXT NOT NULL,              -- YYYY-MM-DD（時系列分割の基準日）
    venue_code TEXT NOT NULL,             -- 01:札幌..10:小倉
    venue_name TEXT NOT NULL,
    race_num INTEGER NOT NULL,            -- 1..12
    race_name TEXT NOT NULL,
    start_time TEXT,                      -- 発走時刻（例: "15:40"）
    surface TEXT NOT NULL,                -- turf / dirt / obstacle / unknown
    distance INTEGER,                     -- メートル
    direction TEXT,                       -- right / left / straight / unknown
    weather TEXT,
    track_condition TEXT,                 -- 良 / 稍重 / 重 / 不良
    grade_class TEXT,                     -- G1 / G2 / G3 / L / OP / 3勝 / 2勝 / 1勝 / 未勝利 / 新馬
    class_level REAL,                     -- 数値化されたクラス水準レート
    field_size INTEGER,
    first_3f_sec REAL,                    -- 前半3F（秒）
    last_3f_sec REAL,                     -- 後半3F（秒）
    pace_diff_sec REAL,                   -- 前半3F - 後半3F（負=前傾/H, 正=後傾/S）
    pace_label TEXT,                      -- H / M / S
    is_win5_leg INTEGER NOT NULL DEFAULT 0,
    is_finished INTEGER NOT NULL DEFAULT 0,
    race_status TEXT NOT NULL DEFAULT 'UPCOMING',  -- UPCOMING / FINISHED / CANCELED
    source_url TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_races_date
    ON races(race_date, venue_code, race_num);
CREATE INDEX IF NOT EXISTS idx_races_finished_date
    ON races(is_finished, race_date);

-- 3. 競走馬マスタ
CREATE TABLE IF NOT EXISTS horses (
    horse_id TEXT PRIMARY KEY,
    horse_name TEXT NOT NULL,
    sex TEXT,
    birth_year INTEGER,
    sire TEXT,
    dam TEXT,
    damsire TEXT,
    pedigree_fetched_at TEXT,             -- 血統取得完了時刻（ISO8601, NULL=未取得）
    updated_at TEXT NOT NULL
);

-- 4. 出走馬・確定結果テーブル（出馬表と確定結果を一元管理）
CREATE TABLE IF NOT EXISTS race_entries (
    race_id TEXT NOT NULL,
    horse_num INTEGER NOT NULL,
    frame_num INTEGER,
    horse_id TEXT NOT NULL,
    horse_name TEXT NOT NULL,
    sex TEXT,
    age INTEGER,
    weight_carried REAL,                  -- 斤量（kg）
    jockey_id TEXT,
    jockey_name TEXT,
    trainer_id TEXT,
    trainer_name TEXT,
    horse_weight INTEGER,                 -- 馬体重（kg）
    weight_diff INTEGER,                  -- 前走比馬体重増減
    finish_pos INTEGER,                   -- 確定着順（取消・中止・未確定はNULL）
    finish_status TEXT,                   -- OK / 取消 / 除外 / 中止 / 失格 / UPCOMING
    finish_time_sec REAL,                 -- 走破タイム（秒）
    margin TEXT,                          -- 着差表記
    last_3f REAL,                         -- 上がり3F（秒）
    corner_positions TEXT,                -- 通過順位（例: "3-3-2-2"）※L4専用
    win_odds REAL,                        -- 単勝オッズ ※EV/比較専用
    popularity INTEGER,                   -- 人気順 ※EV/比較専用
    prize_man_yen REAL,                   -- 本賞金（万円）
    updated_at TEXT NOT NULL,
    PRIMARY KEY (race_id, horse_num),
    FOREIGN KEY (race_id) REFERENCES races(race_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_entries_horse_id
    ON race_entries(horse_id, race_id);
CREATE INDEX IF NOT EXISTS idx_entries_jockey_id
    ON race_entries(jockey_id, race_id);
CREATE INDEX IF NOT EXISTS idx_entries_trainer_id
    ON race_entries(trainer_id, race_id);

-- 5. 馬過去走履歴（db.netkeiba.com/horse/{horse_id} からの補完履歴）
--    対象レース以外の過去走（地方・過去年含む）をリーク防止付きで参照可能にする
CREATE TABLE IF NOT EXISTS horse_past_runs (
    horse_id TEXT NOT NULL,
    run_date TEXT NOT NULL,               -- YYYY-MM-DD
    race_id TEXT,
    venue_name TEXT,
    race_name TEXT,
    surface TEXT,
    distance INTEGER,
    track_condition TEXT,
    grade_class TEXT,
    field_size INTEGER,
    frame_num INTEGER,
    horse_num INTEGER,
    finish_pos INTEGER,
    finish_status TEXT,
    weight_carried REAL,
    finish_time_sec REAL,
    last_3f REAL,
    corner_positions TEXT,
    horse_weight INTEGER,
    weight_diff INTEGER,
    win_odds REAL,
    popularity INTEGER,
    jockey_name TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (horse_id, run_date, race_name)
);

CREATE INDEX IF NOT EXISTS idx_past_runs_horse_date
    ON horse_past_runs(horse_id, run_date);

-- 6. 確定払戻金テーブル
CREATE TABLE IF NOT EXISTS payouts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id TEXT NOT NULL,
    bet_type TEXT NOT NULL,               -- tansho / fukusho / wakuren / umaren / wide / umatan / sanrenpuku / sanrentan
    combination TEXT NOT NULL,            -- 正規化済み組番（例: "3-7-10", "7"）
    payout_yen INTEGER NOT NULL,          -- 100円あたり払戻金
    popularity INTEGER,
    updated_at TEXT NOT NULL,
    UNIQUE (race_id, bet_type, combination),
    FOREIGN KEY (race_id) REFERENCES races(race_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_payouts_race_type
    ON payouts(race_id, bet_type);

-- 7. オッズスナップショット（直前オッズ／確定オッズを時系列記録）
CREATE TABLE IF NOT EXISTS odds_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    race_id TEXT NOT NULL,
    bet_type TEXT NOT NULL,
    combination TEXT NOT NULL,
    odds REAL NOT NULL,
    odds_max REAL,                        -- 複勝・ワイドの上限オッズ
    is_final INTEGER NOT NULL DEFAULT 0,
    fetched_at TEXT NOT NULL,
    FOREIGN KEY (race_id) REFERENCES races(race_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_odds_race_type_fetched
    ON odds_snapshots(race_id, bet_type, fetched_at);

-- 8. バックテスト実行ログ（Phase 4で詳細記録）
CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    train_start_date TEXT NOT NULL,
    test_start_date TEXT NOT NULL,
    test_end_date TEXT NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL
);

-- 9. バックフィル・血統収集チェックポイント（中断再開・冪等制御）
CREATE TABLE IF NOT EXISTS backfill_checkpoints (
    task_key TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,              -- month_backfill / pedigree_batch
    scope_start TEXT,
    scope_end TEXT,
    status TEXT NOT NULL DEFAULT 'RUNNING',  -- RUNNING / DONE / PARTIAL / PAUSED_403
    processed_items INTEGER NOT NULL DEFAULT 0,
    total_items INTEGER NOT NULL DEFAULT 0,
    last_cursor TEXT,
    error_message TEXT,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
