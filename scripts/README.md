# ジェミ予想3（Jemi Yosou Next）

直交分離4レイヤーアーキテクチャ・LightGBM確率キャリブレーション・1,000回モンテカルロ試走・厳格ウォークフォワード検証・EVベース買い目最適化を備えた、次世代JRA中央競馬予想＆検証システムです。

> **セキュリティ境界**：本リポジトリはデータ収集・特徴量生成・モデル学習・バックテスト検証・互換JSON出力・Webダッシュボード表示までを責務とします。即PAT認証情報や自動投票処理は一切含みません。

---

## 直交分離4レイヤーアーキテクチャ（重複カウント構造禁止）

すべての変数は [`config/feature_registry.yaml`](config/feature_registry.yaml) で排他的レイヤー所有権を持ち、[`registry_guard.py`](src/jemi_yosou/features/registry_guard.py) と自動テストによりレイヤー横断の重複評価を実行時に禁止しています。

- **Layer 1（馬単体の客観特徴量・25変数）**：レース内相対スピード指数・ピーク上振れ差・上昇トレンド・近3走相対着順・上がり3F偏差値・斤量・クラス水準・相対距離/馬場適性・騎手/厩舎365日ローリング実績・休養間隔（すべて対象レース前日以前 `< race_date` のみで算出、全変数 VIF 1.06〜2.62）
- **Layer 2（人間による映像定性DB）**：`data/horse_features.json`（前走不利・外回しロス・余力残し等。タイムディケイ **60日100% / 61〜90日50% / 91日以降0%** 付きで1回のみ独立特徴量として投入）
- **Layer 3（LightGBM 基礎勝率・複勝率モデル）**：L1＋L2のみを入力し、時系列分割＋Platt/Isotonic確率キャリブレーションで展開フラット前提の基礎能力を出力
- **Layer 4（1,000回モンテカルロ試走）**：枠番・脚質・展開ペース・馬群詰まりリスクはL1〜L3に一切入れず、Gumbel-Max整合の1,000回試走内のみで一元計算して最終1着/3着内/同時着順確率を算出（元スコアへの再加算は厳禁）

---

## 主要CLIコマンド（週末運用＆検証）

```bash
# 1. 直交性・重複ゼロ監査（レジストリ＆実データVIF・相関）
jemi audit-registry
jemi audit-features

# 2. netkeiba からの安全データ収集（0.6〜1.0s sleep + SQLite gzipキャッシュ）
jemi collect-date 2026-12-13 --min-race-num 9 --max-race-num 12 --past5 --odds
jemi collect-range --start-date 2026-09-01 --end-date 2026-12-13 --min-race-num 9 --max-race-num 12 --past5
jemi collect-odds-range --start-date 2026-09-01 --end-date 2026-12-13

# 3. 厳格ウォークフォワード検証（SHAP寄与度・全5券種EV比較 -> docs/backtest_report.json）
jemi backtest --test-start-month 2026-09

# 4. 【週末ワンコマンド運用】土日複数日のリークゼロ予測・1,000回MC試走・互換JSON出力
jemi predict --date 2026-12-12 --date 2026-12-13 --ev-threshold 1.80 --refresh-odds

# 5. 【発走直前リフレッシュ】最新オッズのみ再取得して EV・BUY/SKIP・互換JSONを数秒で最新化
jemi refresh-odds --ev-threshold 1.80 --wide-ev-threshold 1.25

# 6. ローカルWebダッシュボード＆Layer 2映像メモ管理サーバー起動
jemi serve --host 127.0.0.1 --port 8080

# 7. 【テスト・動作確認専用】確定結果からのオラクル・リプレイ（本番から物理隔離・data/test_replay/へ出力）
jemi replay-oracle --date 2025-12-28
```

---

## 既存ツール互換JSON出力（`buy_sokupat_jemi2.py` 互換）

- `docs/predictions.json`：トップレベル `race_date`, `available_dates`, `generated_at`, `races[]`（各レースに `race_date`, `race_no`, `venue`, `race_name`, `start_time`, `rank`, `confidence`, `action`, `box_numbers` を完全保証）
- `docs/win5.json`：`target_date`, `race_date`, `legs[]`（5レースの1着確率特化ランキング）, `presets`（`compact` 16点 / `standard` 48点 / `aggressive` 96点 の大域最適フォーメーション）

---

## テスト＆フロントエンドビルド

```bash
pytest
ruff check src tests
cd web && npm run build   # docs/index.html + docs/assets/ をビルド出力
```
