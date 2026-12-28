"""ジェミ予想3（Jemi Yosou Next）統合CLI。"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from jemi_yosou.config import load_settings
from jemi_yosou.db.repository import DatabaseRepository
from jemi_yosou.features.registry_guard import FeatureRegistryGuard
from jemi_yosou.scraper.collector import NetkeibaCollector

app = typer.Typer(
    name="jemi",
    help="ジェミ予想3（Jemi Yosou Next）：直交分離アーキテクチャ採用 JRA競馬予想・検証CLI",
    no_args_is_help=True,
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@app.command("init-db")
def init_db() -> None:
    """SQLiteデータベースとテーブル群を初期化する。"""
    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    summary = repo.get_db_summary()
    console.print(f"[green]SQLite DBを初期化しました:[/green] {settings.db_file}")
    console.print(summary)


@app.command("audit-registry")
def audit_registry() -> None:
    """feature_registry.yaml の直交分離・重複ゼロ監査を実行する。"""
    settings = load_settings()
    guard = FeatureRegistryGuard(settings.feature_registry_file)
    report = guard.audit_zero_overlap()

    table = Table(title="直交分離 特徴量レジストリ監査結果")
    table.add_column("レイヤー", style="cyan")
    table.add_column("登録変数数", justify="right", style="magenta")
    for layer, cnt in report["counts"].items():
        table.add_row(str(layer), str(cnt))
    console.print(table)

    if report["passed"]:
        console.print("[bold green]PASS: レイヤー間重複は 0 件です（完全直交）。[/bold green]")
    else:
        console.print(f"[bold red]FAIL: 重複検知 -> {report['overlaps']}[/bold red]")
        raise typer.Exit(code=1)


@app.command("collect-date")
def collect_date(
    race_date: str = typer.Argument(..., help="収集対象の開催日（YYYY-MM-DD）"),
    min_race_num: int = typer.Option(1, "--min-race-num", help="収集開始レース番号（例: 9）"),
    max_race_num: int = typer.Option(12, "--max-race-num", help="収集終了レース番号（例: 12）"),
    include_past5: bool = typer.Option(True, "--past5/--no-past5", help="出走馬の過去5走も同時収集"),
    include_odds: bool = typer.Option(False, "--odds/--no-odds", help="全券種オッズも同時収集"),
    only_finished: bool = typer.Option(True, "--only-finished/--include-upcoming", help="確定済みレースのみ"),
    wait_until_ready: bool = typer.Option(
        False, "--wait-until-ready", help="混雑や枠順/結果未反映時に断続リトライして全レース完了まで待機"
    ),
    retry_max_minutes: float = typer.Option(60.0, "--retry-max-minutes", help="断続リトライの最大待機時間（分）"),
    retry_interval_sec: float = typer.Option(600.0, "--retry-interval-sec", help="断続リトライの間隔（秒）"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """指定開催日のJRAレースデータをnetkeibaから安全収集・キャッシュ蓄積する。"""
    _configure_logging(verbose)
    settings = load_settings()
    collector = NetkeibaCollector(settings)
    if wait_until_ready:
        outcome = collector.collect_date_with_retry(
            race_date=race_date,
            min_race_num=min_race_num,
            max_race_num=max_race_num,
            include_past5=include_past5,
            include_odds=include_odds,
            only_finished=only_finished,
            max_wait_minutes=retry_max_minutes,
            retry_interval_seconds=retry_interval_sec,
        )
        summary = outcome.value
        if summary is None:
            console.print(f"[bold red]収集失敗 ({race_date}): {outcome.last_reason}[/bold red]")
            raise typer.Exit(code=1)
        console.print(
            f"[cyan]断続リトライ結果:[/cyan] succeeded={outcome.succeeded} / "
            f"試行={outcome.attempts}回 / {outcome.last_reason}"
        )
    else:
        summary = collector.collect_date(
            race_date=race_date,
            min_race_num=min_race_num,
            max_race_num=max_race_num,
            include_past5=include_past5,
            include_odds=include_odds,
            only_finished=only_finished,
        )

    table = Table(title=f"収集完了レポート ({race_date})")
    table.add_column("項目", style="cyan")
    table.add_column("件数", justify="right", style="green")
    table.add_row("対象レース数 / 保存", f"{summary.expected_races} / {summary.races_saved}")
    table.add_row("保存出走レコード数", str(summary.entries_saved))
    table.add_row("保存払戻金レコード数", str(summary.payouts_saved))
    table.add_row("保存過去走レコード数", str(summary.past_runs_saved))
    table.add_row("保存オッズレコード数", str(summary.odds_saved))
    table.add_row("未確定 / スキップ", f"{len(summary.incomplete_race_ids)} / {len(summary.skipped_race_ids)}")
    if summary.canceled_race_ids:
        table.add_row("中止レース数", str(len(summary.canceled_race_ids)))
    if summary.win5_payouts_saved:
        table.add_row("WIN5払戻レコード数", str(summary.win5_payouts_saved))
    table.add_row("HTTPキャッシュヒット", str(summary.cache_hits))
    table.add_row("実ネットワーク送信数", str(summary.network_requests))
    console.print(table)


@app.command("collect-range")
def collect_range(
    start_date: str = typer.Option(..., "--start-date", help="開始日（YYYY-MM-DD）"),
    end_date: str = typer.Option(..., "--end-date", help="終了日（YYYY-MM-DD）"),
    min_race_num: int = typer.Option(9, "--min-race-num", help="収集開始レース番号（デフォルト9R〜）"),
    max_race_num: int = typer.Option(12, "--max-race-num", help="収集終了レース番号"),
    include_past5: bool = typer.Option(True, "--past5/--no-past5"),
    include_odds: bool = typer.Option(False, "--odds/--no-odds"),
    skip_existing: bool = typer.Option(
        True,
        "--skip-existing/--force-recollect",
        help="DBに確定済みレースが既に保存されている場合は再取得をスキップする（中断再開・負荷軽減）",
    ),
    max_dates: Optional[int] = typer.Option(None, "--max-dates", help="1回の実行で処理する最大開催日数"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """指定期間のJRA開催日をカレンダーから自動抽出し、段階的に過去データを蓄積する。"""
    _configure_logging(verbose)
    settings = load_settings()
    collector = NetkeibaCollector(settings)

    d_start = date.fromisoformat(start_date)
    d_end = date.fromisoformat(end_date)
    if d_start > d_end:
        raise typer.BadParameter("start-date は end-date 以下を指定してください。")

    target_dates = collector.discover_kaisai_dates_in_range(start_date=start_date, end_date=end_date)

    skipped_dates = 0
    if skip_existing:
        with collector.repo.connect() as conn:
            existing_counts = {
                str(r["race_date"]): int(r["cnt"])
                for r in conn.execute(
                    """
                    SELECT race_date, COUNT(*) AS cnt
                    FROM races
                    WHERE is_finished = 1 AND race_date >= ? AND race_date <= ?
                      AND race_num >= ? AND race_num <= ?
                    GROUP BY race_date;
                    """,
                    (start_date, end_date, min_race_num, max_race_num),
                ).fetchall()
            }
        # すでにその開催日の対象Rが保存済み（最低1会場分=4R以上）の日付はスキップし、未収集日だけ進める
        min_expected = max(1, max_race_num - min_race_num + 1)
        filtered = [d for d in target_dates if existing_counts.get(d, 0) < min_expected]
        skipped_dates = len(target_dates) - len(filtered)
        target_dates = filtered

    if max_dates is not None:
        target_dates = target_dates[:max_dates]

    console.print(
        f"[cyan]対象開催日数:[/cyan] {len(target_dates)}日 ({start_date} 〜 {end_date})"
        + (f" [dim](既存スキップ: {skipped_dates}日)[/dim]" if skipped_dates else "")
    )
    total_races = 0
    failed_dates: list[str] = []
    for idx, d_str in enumerate(target_dates, start=1):
        try:
            res = collector.collect_date(
                race_date=d_str,
                min_race_num=min_race_num,
                max_race_num=max_race_num,
                include_past5=include_past5,
                include_odds=include_odds,
                only_finished=True,
                skip_already_ready=skip_existing,
            )
            total_races += res.races_saved
            console.print(
                f"  [{idx}/{len(target_dates)}] {d_str}: "
                f"races={res.races_saved}, entries={res.entries_saved}, "
                f"payouts={res.payouts_saved}, past={res.past_runs_saved}, "
                f"net_req={res.network_requests}, cache={res.cache_hits}"
            )
        except Exception as exc:
            failed_dates.append(d_str)
            logging.getLogger(__name__).warning("期間収集スキップ (%s): %s", d_str, exc)
            console.print(f"  [yellow][{idx}/{len(target_dates)}] {d_str}: 一時エラーのためスキップ ({exc})[/yellow]")

    if failed_dates:
        joined = ", ".join(failed_dates)
        console.print(
            f"[yellow]警告: 一部開催日({len(failed_dates)}日: {joined})は通信エラー等でスキップしました。[/yellow]"
        )
    console.print(f"[bold green]期間収集完了：合計 {total_races} レースを蓄積しました。[/bold green]")


@app.command("collect-odds-range")
def collect_odds_range(
    start_date: str = typer.Option(..., "--start-date", help="開始日（YYYY-MM-DD）"),
    end_date: str = typer.Option(..., "--end-date", help="終了日（YYYY-MM-DD）"),
    include_tansho_fukusho: bool = typer.Option(False, "--include-win-place", help="単勝・複勝APIも同時取得"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """蓄積済み確定レースに対して、馬連・ワイド・3連複オッズをキャッシュ優先で安全補完する。"""
    _configure_logging(verbose)
    settings = load_settings()
    collector = NetkeibaCollector(settings)

    with collector.repo.connect() as conn:
        rows = conn.execute(
            """
            SELECT race_id, race_date FROM races
            WHERE is_finished = 1 AND race_date >= ? AND race_date <= ?
            ORDER BY race_date ASC, race_id ASC;
            """,
            (start_date, end_date),
        ).fetchall()

    bet_types = (
        ("tansho", "fukusho", "umaren", "wide", "sanrenpuku")
        if include_tansho_fukusho
        else ("umaren", "wide", "sanrenpuku")
    )
    console.print(f"[cyan]オッズ補完対象:[/cyan] {len(rows)}レース ({start_date} 〜 {end_date}) / 券種={bet_types}")

    total_odds = 0
    for idx, row in enumerate(rows, start=1):
        rid = str(row["race_id"])
        try:
            saved = collector.collect_race_odds(race_id=rid, bet_types=bet_types, is_final=True)
            total_odds += saved
        except Exception as exc:
            logging.getLogger(__name__).warning("オッズ取得スキップ %s: %s", rid, exc)
        if idx % 25 == 0 or idx == len(rows):
            console.print(
                f"  [{idx}/{len(rows)}] {row['race_date']} {rid}: "
                f"total_odds={total_odds:,}, net_req={collector.client.stats.network_requests}, "
                f"cache={collector.client.stats.cache_hits}"
            )

    console.print(f"[bold green]オッズ補完完了：合計 {total_odds:,} 件を保存しました。[/bold green]")


@app.command("db-status")
def db_status() -> None:
    """現在のSQLite蓄積データ件数・期間サマリーを表示する。"""
    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    stats = repo.get_db_summary()

    table = Table(title=f"SQLite DB ステータス ({settings.db_file})")
    table.add_column("テーブル / 指標", style="cyan")
    table.add_column("値", justify="right", style="magenta")
    for k, v in stats.items():
        table.add_row(str(k), str(v))
    if settings.db_file.exists():
        size_mb = settings.db_file.stat().st_size / (1024 * 1024)
        table.add_row("db_file_size_mb", f"{size_mb:.2f} MB")
    console.print(table)


@app.command("db-compact")
def db_compact(
    keep_days: int = typer.Option(14, "--keep-days", help="未確定系キャッシュを残す日数（デフォルト14日）"),
    purge_finished_html: bool = typer.Option(
        True,
        "--purge-finished-html/--keep-finished-html",
        help="確定済みレースの生HTMLキャッシュを削除する（構造化データは保持）",
    ),
    purge_all_cache: bool = typer.Option(
        False,
        "--purge-all-cache",
        help="http_cache テーブルの全行を削除して最大限に軽量化する",
    ),
    vacuum: bool = typer.Option(True, "--vacuum/--no-vacuum", help="削除後に SQLite VACUUM を実行する"),
) -> None:
    """確定済みレースの http_cache を掃除＋VACUUMして SQLite DB を軽量化する（学習・払戻データは保持）。"""
    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    res = repo.compact_http_cache(
        keep_days=keep_days,
        purge_finished_html=purge_finished_html,
        purge_all_http_cache=purge_all_cache,
        vacuum=vacuum,
    )
    before_mb = res["before_bytes"] / (1024 * 1024)
    after_mb = res["after_bytes"] / (1024 * 1024)
    saved_mb = res["saved_bytes"] / (1024 * 1024)
    console.print(
        f"[bold green]DB軽量化完了:[/bold green] "
        f"{before_mb:.2f} MB -> {after_mb:.2f} MB (削減 {saved_mb:.2f} MB) | "
        f"http_cache削除: {res['deleted_http_cache_rows']:,}件 / 残存: {res['remaining_http_cache_rows']:,}件"
    )


@app.command("db-export-seed")
def db_export_seed(
    output: str = typer.Option(
        "data/jemi_yosou_seed.db.gz",
        "--output",
        "-o",
        help="出力先の軽量シードDB（.db.gz）パス",
    ),
    keep_http_cache: bool = typer.Option(
        False, "--keep-http-cache", help="http_cache も含める（デフォルトは除外して軽量化）"
    ),
) -> None:
    """GitHub Releases / Actions 復元用の軽量シードDB（.db.gz）を生成する（元のDBは変更しない）。"""
    from pathlib import Path

    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    res = repo.export_seed_gzip(output_path=Path(output), strip_http_cache=not keep_http_cache)
    console.print(
        f"[bold green]シードDB出力完了:[/bold green] {res['output_path']} | "
        f"確定 {res['finished_races']}R ({res['min_race_date']}〜{res['max_race_date']}) | "
        f"展開後 {res['raw_bytes'] / (1024 * 1024):.2f} MB -> gzip {res['gzip_bytes'] / (1024 * 1024):.2f} MB"
    )


@app.command("db-restore-seed")
def db_restore_seed(
    seed_file: str = typer.Argument(..., help="復元元のシードDB（.db.gz）ファイルパス"),
    overwrite: bool = typer.Option(False, "--overwrite", help="既存DBの件数に関わらず強制上書き復元する"),
) -> None:
    """軽量シードDB（.db.gz）から data/jemi_yosou.db を安全に復元する。"""
    from pathlib import Path

    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    res = repo.restore_seed_gzip(seed_path=Path(seed_file), overwrite=overwrite)
    color = "green" if res["restored"] else "yellow"
    console.print(f"[{color}]{res['reason']}[/{color}]")


@app.command("audit-features")
def audit_features(
    start_date: Optional[str] = typer.Option(None, "--start-date", help="監査対象の開始日（YYYY-MM-DD）"),
    end_date: Optional[str] = typer.Option(None, "--end-date", help="監査対象の終了日（YYYY-MM-DD）"),
    save_json: Optional[str] = typer.Option(None, "--save-json", help="監査結果JSONの保存先パス"),
) -> None:
    """蓄積データからLayer 1+2特徴量を生成し、欠損率・相関係数・VIF・L1↔L4クロス相関を監査する。"""
    import json
    from pathlib import Path

    import pandas as pd

    from jemi_yosou.backtest.audit import compute_multicollinearity_audit
    from jemi_yosou.features.layer1_intrinsic import OrthogonalFeatureBuilder

    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    builder = OrthogonalFeatureBuilder(settings, repo=repo)
    df, feature_cols = builder.build_dataset(start_date=start_date, end_date=end_date)

    if df.empty:
        console.print("[yellow]監査対象のデータがまだありません。先にデータを収集してください。[/yellow]")
        raise typer.Exit(code=1)

    # L1↔L4 暗黙的クロス相関チェック用に枠番・馬番・過去1角相対位置（L4専用変数）を別途取得
    with repo.connect() as conn:
        l4_rows = pd.read_sql_query(
            """
            SELECT race_id, horse_id, frame_num AS l4_frame_num, horse_num AS l4_horse_num
            FROM race_entries;
            """,
            conn,
        )
    merged_l4 = df[["race_id", "horse_id"]].merge(l4_rows, on=["race_id", "horse_id"], how="left")
    l4_ref = merged_l4[["l4_frame_num", "l4_horse_num"]]

    report = compute_multicollinearity_audit(
        df=df,
        feature_cols=feature_cols,
        audit_config=settings.audit,
        l4_reference_df=l4_ref,
    )

    console.print(
        f"[cyan]監査対象:[/cyan] {report.n_rows:,} 行 "
        f"({df['race_id'].nunique():,} レース, 期間: {df['race_date'].min()} 〜 {df['race_date'].max()})"
    )

    vif_table = Table(title="Layer 1 + Layer 2 VIF（分散拡大係数）上位・監査一覧")
    vif_table.add_column("特徴量", style="cyan")
    vif_table.add_column("欠損率", justify="right")
    vif_table.add_column("VIF", justify="right")
    vif_table.add_column("判定", justify="center")
    for feat, vif_val in sorted(report.vif_scores.items(), key=lambda x: x[1], reverse=True):
        miss = report.missing_rates.get(feat, 0.0)
        if vif_val >= settings.audit.vif_error_threshold:
            status = "[bold red]ERROR (>=10)[/bold red]"
        elif vif_val >= settings.audit.vif_warning_threshold:
            status = "[yellow]WARN (>=5)[/yellow]"
        else:
            status = "[green]OK[/green]"
        vif_table.add_row(feat, f"{miss * 100:.1f}%", f"{vif_val:.2f}", status)
    console.print(vif_table)

    if report.constant_features:
        console.print(f"[dim]定数列（未登録/全0等）: {', '.join(report.constant_features)}[/dim]")

    if report.high_correlation_pairs:
        corr_tbl = Table(title=f"高相関ペア (|r| >= {settings.audit.correlation_warning_threshold})")
        corr_tbl.add_column("特徴量A", style="cyan")
        corr_tbl.add_column("特徴量B", style="cyan")
        corr_tbl.add_column("Pearson r", justify="right", style="yellow")
        for p in report.high_correlation_pairs:
            corr_tbl.add_row(p["feature_a"], p["feature_b"], f"{p['pearson_r']:+.4f}")
        console.print(corr_tbl)
    else:
        console.print("[green]高相関ペア (|r| >= 0.80): 0 件[/green]")

    if report.cross_layer_correlations:
        console.print(f"[yellow]L1/L2 ↔ L4 クロス相関 (|r| >= 0.25): {report.cross_layer_correlations}[/yellow]")
    else:
        console.print("[green]L1/L2 ↔ L4 クロス相関 (|r| >= 0.25): 0 件（直交性良好）[/green]")

    if save_json:
        out_p = Path(save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[green]監査レポートJSONを保存しました:[/green] {out_p}")

    if report.passed:
        console.print("[bold green]PASS: 多重共線性エラー（VIF >= 10.0）は 0 件です。[/bold green]")
    else:
        console.print(f"[bold red]FAIL: VIF >= 10.0 検知 -> {report.vif_errors}[/bold red]")


@app.command("replay-oracle")
def replay_oracle(
    race_date: str = typer.Option(..., "--date", help="確定結果を再現する開催日（YYYY-MM-DD）"),
    output_dir: Optional[str] = typer.Option(
        None,
        "--out-dir",
        help="出力先ディレクトリ（未指定時は安全な data/test_replay/ に固定）",
    ),
) -> None:
    """【テスト・動作確認専用】確定結果からオラクル・リプレイJSONを生成する（本番予想とは完全隔離）。"""
    from pathlib import Path

    from jemi_yosou.testing.oracle_replay import export_oracle_replay

    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    out = Path(output_dir) if output_dir else None
    pred_path, win5_path = export_oracle_replay(repo, race_date=race_date, output_dir=out)
    console.print("[bold yellow]TEST_ORACLE_REPLAY（テスト・動作確認専用）JSONを出力しました:[/bold yellow]")
    console.print(f"  - predictions: {pred_path}")
    console.print(f"  - win5:        {win5_path}")


@app.command("evaluate-phase3")
def evaluate_phase3(
    test_ratio: float = typer.Option(0.30, "--test-ratio", help="末尾ホールドアウトの未知テスト期間比率"),
    save_report: str = typer.Option(
        "data/phase3_ablation_report.json",
        "--save-report",
        help="アブレーション検証レポートJSON保存先",
    ),
    save_model: str = typer.Option(
        "data/models/layer3_bundle.pkl",
        "--save-model",
        help="学習済みLayer 3モデルバンドル保存先",
    ),
) -> None:
    """厳密な時系列分割上で Layer 3（ML＋キャリブレーション）と Layer 4（1,000回MC試走）をアブレーション比較する。"""
    import json
    from pathlib import Path

    from jemi_yosou.backtest.phase3_ablation import run_phase3_ablation

    settings = load_settings()
    report, _, mc_params = run_phase3_ablation(
        settings=settings,
        test_ratio=test_ratio,
        save_model_path=save_model,
    )

    out_p = Path(save_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    sp = report["split_summary"]
    console.print(
        f"[cyan]時系列分割:[/cyan] 学習 {sp['train_date_range'][0]}〜{sp['train_date_range'][1]} "
        f"({sp['train_races']}R) → 完全未知テスト {sp['test_date_range'][0]}〜{sp['test_date_range'][1]} "
        f"({sp['test_races']}R / {sp['test_rows']:,}頭)"
    )
    console.print(
        f"[cyan]選択キャリブレータ:[/cyan] Win={report['calibration_selection']['win']['selected_method']} / "
        f"Place={report['calibration_selection']['place']['selected_method']}"
    )
    console.print(f"[cyan]校正済みLayer 4 MC係数:[/cyan] {mc_params.to_dict()}")

    tbl = Table(title="Phase 3 アブレーション比較（完全未知テスト期間・1着予測）")
    tbl.add_column("モデル", style="cyan")
    tbl.add_column("LogLoss", justify="right")
    tbl.add_column("Brier", justify="right")
    tbl.add_column("ECE", justify="right")
    tbl.add_column("ROC-AUC", justify="right")
    tbl.add_column("1位勝率", justify="right")
    tbl.add_column("1位複勝率", justify="right")

    for key in (
        "uniform_baseline",
        "layer3_raw",
        "layer3_calibrated",
        "layer3_plus_layer4_mc",
        "market_odds_reference",
    ):
        item = report["ablation"][key]
        w = item["win"]
        tbl.add_row(
            item["model"],
            f"{w['log_loss']:.5f}",
            f"{w['brier_score']:.5f}",
            f"{w['ece']:.5f}",
            f"{w['roc_auc']:.4f}",
            f"{item['top1_win_rate'] * 100:.1f}%",
            f"{item['top1_place_rate'] * 100:.1f}%",
        )
    console.print(tbl)

    tbl_p = Table(title="Phase 3 アブレーション比較（完全未知テスト期間・3着内予測）")
    tbl_p.add_column("モデル", style="cyan")
    tbl_p.add_column("LogLoss", justify="right")
    tbl_p.add_column("Brier", justify="right")
    tbl_p.add_column("ECE", justify="right")
    tbl_p.add_column("ROC-AUC", justify="right")
    for key in ("uniform_baseline", "layer3_raw", "layer3_calibrated", "layer3_plus_layer4_mc"):
        item = report["ablation"][key]
        p = item["place"]
        tbl_p.add_row(
            item["model"],
            f"{p['log_loss']:.5f}",
            f"{p['brier_score']:.5f}",
            f"{p['ece']:.5f}",
            f"{p['roc_auc']:.4f}",
        )
    console.print(tbl_p)
    console.print(f"[green]詳細レポート保存先:[/green] {out_p}")


@app.command("backtest")
def backtest(
    test_start_month: str = typer.Option(
        "2026-09", "--test-start-month", help="ウォークフォワードテスト開始月(YYYY-MM)"
    ),
    granularity: str = typer.Option(
        "monthly",
        "--granularity",
        help="ウォークフォワード分割粒度（monthly: 月単位 / daily: 開催日単位）",
    ),
    test_start_date: Optional[str] = typer.Option(
        None,
        "--test-start-date",
        help="daily指定時のテスト開始開催日(YYYY-MM-DD、未指定時はtest-start-monthの1日)",
    ),
    save_report: str = typer.Option(
        "docs/backtest_report.json",
        "--save-report",
        help="バックテスト・SHAP・VIF総合レポートJSON保存先",
    ),
) -> None:
    """厳格な時系列ウォークフォワード検証・SHAP寄与度・全5券種EV比較を実行しレポートを出力する。"""
    import json
    from pathlib import Path
    from typing import Literal, cast

    from jemi_yosou.backtest.walk_forward import run_walk_forward_backtest

    if granularity not in ("monthly", "daily"):
        raise typer.BadParameter("--granularity は 'monthly' または 'daily' を指定してください。")

    settings = load_settings()
    report = run_walk_forward_backtest(
        settings=settings,
        test_start_month=test_start_month,
        granularity=cast(Literal["monthly", "daily"], granularity),
        test_start_date=test_start_date,
    )

    out_p = Path(save_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    wf = report["walk_forward_summary"]
    console.print(
        f"[cyan]ウォークフォワード検証 ({wf['granularity']}):[/cyan] {wf['n_folds']}フォールド / "
        f"全DB期間 {wf['full_date_range'][0]}〜{wf['full_date_range'][1]} ({wf['total_db_races']}R) / "
        f"検証 {wf['oos_date_range'][0]}〜{wf['oos_date_range'][1]} "
        f"({wf['oos_races']}R / {wf['oos_rows']:,}頭)"
    )
    console.print(f"[cyan]オッズカバレッジ:[/cyan] {wf['odds_coverage']}")

    # 1. ベースライン（3着内予測影響比較：L4 MC vs L3単体）
    tbl_base = Table(title="ベースライン比較（フィルタなし全レース 3連複5頭BOX 1,000円固定）")
    tbl_base.add_column("方式", style="cyan")
    tbl_base.add_column("投資R", justify="right")
    tbl_base.add_column("的中率", justify="right")
    tbl_base.add_column("回収率(ROI)", justify="right", style="bold")
    tbl_base.add_column("純損益", justify="right")
    tbl_base.add_column("最大DD", justify="right")
    tbl_base.add_column("最大連敗", justify="right")
    for k, item in report["baseline_comparison"].items():
        tbl_base.add_row(
            k,
            str(item["buy_races"]),
            f"{item['hit_rate'] * 100:.1f}%",
            f"{item['roi_pct']:.1f}%",
            f"{item['net_profit_yen']:+,}円",
            f"{item['max_drawdown_yen']:,}円",
            str(item["max_losing_streak"]),
        )
    console.print(tbl_base)

    # 2. 券種×EV閾値 比較表
    tbl_mat = Table(title="全5券種 × EV閾値 比較シミュレーション（完全未知ウォークフォワード）")
    tbl_mat.add_column("券種戦略", style="cyan")
    tbl_mat.add_column("EV閾値", justify="right")
    tbl_mat.add_column("BUY数", justify="right")
    tbl_mat.add_column("的中率", justify="right")
    tbl_mat.add_column("総投資", justify="right")
    tbl_mat.add_column("総払戻", justify="right")
    tbl_mat.add_column("ROI", justify="right", style="bold")
    tbl_mat.add_column("最大DD", justify="right")
    tbl_mat.add_column("連敗", justify="right")

    for row in report["strategy_matrix"]:
        tbl_mat.add_row(
            row["strategy"],
            f"{row['ev_threshold']:.2f}",
            f"{row['buy_races']}/{row['total_races']}",
            f"{row['hit_rate'] * 100:.1f}%",
            f"{row['total_stake_yen']:,}",
            f"{row['total_return_yen']:,}",
            f"{row['roi_pct']:.1f}%",
            f"{row['max_drawdown_yen']:,}",
            str(row["max_losing_streak"]),
        )
    console.print(tbl_mat)

    # 3. SHAP上位特徴量（Win / Place）
    tbl_shap = Table(title="SHAP特徴量寄与度 TOP 8（Winモデル / Placeモデル）")
    tbl_shap.add_column("順位", justify="right")
    tbl_shap.add_column("Winモデル特徴量", style="cyan")
    tbl_shap.add_column("寄与%", justify="right")
    tbl_shap.add_column("Placeモデル特徴量", style="magenta")
    tbl_shap.add_column("寄与%", justify="right")
    sw = report["shap_importance"]["win"]
    sp = report["shap_importance"]["place"]
    for i in range(min(8, len(sw), len(sp))):
        tbl_shap.add_row(
            str(i + 1),
            sw[i]["feature"],
            f"{sw[i]['share_pct']:.1f}%",
            sp[i]["feature"],
            f"{sp[i]['share_pct']:.1f}%",
        )
    console.print(tbl_shap)
    console.print(f"[green]総合バックテストレポート保存先:[/green] {out_p}")


@app.command("predict")
def predict(
    dates: list[str] = typer.Option(
        ..., "--date", "-d", help="予測対象の開催日（複数指定可: -d 2026-12-12 -d 2026-12-13）"
    ),
    min_race_num: int = typer.Option(9, "--min-race-num", help="予測開始レース番号"),
    max_race_num: int = typer.Option(12, "--max-race-num", help="予測終了レース番号"),
    refresh_odds: bool = typer.Option(False, "--refresh-odds", help="発走前の最新オッズをnetkeibaから強制再取得"),
    fetch_missing: bool = typer.Option(True, "--fetch-missing/--no-fetch-missing", help="DB未登録の開催日を自動取得"),
    wait_until_ready: bool = typer.Option(
        False, "--wait-until-ready", help="枠順発表遅延・混雑時に断続リトライして全レース揃うまで待機"
    ),
    retry_max_minutes: float = typer.Option(75.0, "--retry-max-minutes", help="断続リトライの最大待機時間（分）"),
    retry_interval_sec: float = typer.Option(600.0, "--retry-interval-sec", help="断続リトライの間隔（秒）"),
    ev_threshold: float = typer.Option(1.10, "--ev-threshold", help="メイン② 3連複5頭BOXのBUY判定EV閾値"),
    wide_nagashi_ev_threshold: float = typer.Option(
        1.20, "--wide-nagashi-ev-threshold", help="メイン① ワイド◎軸流し3点のBUY判定EV閾値"
    ),
    wide_nagashi_unit_yen: int = typer.Option(
        300, "--wide-nagashi-unit-yen", help="メイン① ワイド◎軸流し3点の1点金額（デフォルト300円×3点＝900円）"
    ),
    wide_ev_threshold: float = typer.Option(1.20, "--wide-ev-threshold", help="主力① ワイドEV厳選のEV閾値"),
    form12_ev_threshold: float = typer.Option(
        1.15, "--form12-ev-threshold", help="主力② 3連複7頭12点フォーメーションのBUY判定EV閾値"
    ),
    upset_ev_threshold: float = typer.Option(
        1.50, "--upset-ev-threshold", help="展開逆転穴馬（ヒモ・抑え専用）のEV閾値"
    ),
    output_dir: Optional[str] = typer.Option(None, "--out-dir", help="JSON出力先（デフォルト: docs/）"),
    allow_past_replay: bool = typer.Option(
        False,
        "--allow-past-replay",
        help="【開発検証専用】発走済み・過去レースの上書きロックを解除（本番では使用禁止）",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """【開催前日・週末ワンコマンド運用】リークゼロ予測・5,000回MC試走・EV判定・互換JSON出力を一括実行する。"""
    from pathlib import Path

    from jemi_yosou.export.weekend_pipeline import run_weekend_prediction

    _configure_logging(verbose)
    settings = load_settings()
    out = Path(output_dir) if output_dir else None

    res = run_weekend_prediction(
        settings=settings,
        dates=dates,
        min_race_num=min_race_num,
        max_race_num=max_race_num,
        fetch_missing=fetch_missing,
        refresh_odds=refresh_odds,
        box_ev_threshold=ev_threshold,
        form12_ev_threshold=form12_ev_threshold,
        wide_nagashi3_ev_threshold=wide_nagashi_ev_threshold,
        wide_nagashi3_unit_yen=wide_nagashi_unit_yen,
        wide_ev_threshold=wide_ev_threshold,
        upset_ev_threshold=upset_ev_threshold,
        wait_until_ready=wait_until_ready,
        retry_max_minutes=retry_max_minutes,
        retry_interval_seconds=retry_interval_sec,
        output_dir=out,
        allow_post_race_overwrite=allow_past_replay,
    )

    tbl = Table(title=f"ジェミ予想3 週末予測出力サマリー ({', '.join(res['dates'])})")
    tbl.add_column("項目", style="cyan")
    tbl.add_column("結果", style="green")
    tbl.add_row("対象レース数", str(res["total_races"]))
    tbl.add_row(
        "メイン① ワイド◎軸流し3点 (900円)",
        f"BUY {res.get('wide_nagashi3_buy_races', 0)}R (EV>={wide_nagashi_ev_threshold:.2f})",
    )
    tbl.add_row(
        "メイン② 3連複5頭BOX (1,000円)",
        f"BUY {res.get('box5_buy_races', 0)}R (EV>={ev_threshold:.2f})",
    )
    tbl.add_row("メイン2本立て 総合 BUY / SKIP", f"BUY {res['buy_races']}R / SKIP {res['skip_races']}R")
    tbl.add_row(
        "発走済ロック / オッズ待ち",
        f"ロック {res.get('locked_races', 0)}R / オッズ待ち {res.get('pending_odds_races', 0)}R",
    )
    tbl.add_row(
        "展開逆転穴馬 / EV通過買い目",
        f"{res.get('upset_candidates_count', 0)}頭 / {res.get('upset_bets_count', 0)}点 (EV>={upset_ev_threshold:.2f})",
    )
    tbl.add_row("WIN5 対象日 / レース数", f"{res['win5_target_date']} ({res['win5_legs']}レース)")
    tbl.add_row("predictions.json", res["predictions_path"])
    tbl.add_row("win5.json", res["win5_path"])
    console.print(tbl)


@app.command("refresh-odds")
def refresh_odds_cmd(
    ev_threshold: float = typer.Option(1.10, "--ev-threshold", help="メイン② 3連複5頭BOXのBUY判定EV閾値"),
    wide_nagashi_ev_threshold: float = typer.Option(
        1.20, "--wide-nagashi-ev-threshold", help="メイン① ワイド◎軸流し3点のBUY判定EV閾値"
    ),
    wide_nagashi_unit_yen: int = typer.Option(
        300, "--wide-nagashi-unit-yen", help="メイン① ワイド◎軸流し3点の1点金額（デフォルト300円×3点＝900円）"
    ),
    wide_ev_threshold: float = typer.Option(1.20, "--wide-ev-threshold", help="主力① ワイドEV厳選のEV閾値"),
    form12_ev_threshold: float = typer.Option(
        1.15, "--form12-ev-threshold", help="主力② 3連複7頭12点フォーメーションのBUY判定EV閾値"
    ),
    upset_ev_threshold: float = typer.Option(
        1.50, "--upset-ev-threshold", help="展開逆転穴馬（ヒモ・抑え専用）のEV閾値"
    ),
    retry_max_minutes: float = typer.Option(
        0.0, "--retry-max-minutes", help="オッズ取得失敗時の断続リトライ最大待機時間（分）"
    ),
    retry_interval_sec: float = typer.Option(300.0, "--retry-interval-sec", help="オッズ断続リトライの間隔（秒）"),
    skip_network: bool = typer.Option(
        False, "--skip-network", help="ネットワーク再取得を省略し閾値変更のみで即時再計算"
    ),
    reinfer_raceday: bool = typer.Option(
        False,
        "--reinfer-raceday/--no-reinfer-raceday",
        help="未発走レースの当日馬体重・最新馬場状態を出馬表から再取得してL3/L4軽量再推論を行う",
    ),
    output_dir: Optional[str] = typer.Option(None, "--out-dir", help="JSON出力先（デフォルト: docs/）"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """【発走直前リフレッシュ】未発走レースの最新オッズのみを再取得し、EV・BUY/SKIP判定・互換JSONを最新化する。"""
    from pathlib import Path

    from jemi_yosou.export.weekend_pipeline import refresh_live_odds_and_recompute

    _configure_logging(verbose)
    settings = load_settings()
    out = Path(output_dir) if output_dir else None
    res = refresh_live_odds_and_recompute(
        settings=settings,
        box_ev_threshold=ev_threshold,
        form12_ev_threshold=form12_ev_threshold,
        wide_nagashi3_ev_threshold=wide_nagashi_ev_threshold,
        wide_nagashi3_unit_yen=wide_nagashi_unit_yen,
        wide_ev_threshold=wide_ev_threshold,
        upset_ev_threshold=upset_ev_threshold,
        retry_max_minutes=retry_max_minutes,
        retry_interval_seconds=retry_interval_sec,
        output_dir=out,
        skip_network=skip_network,
        reinfer_raceday=reinfer_raceday,
    )
    console.print(
        f"[bold green]最新オッズ＆EV更新完了:[/bold green] "
        f"{', '.join(res['dates'])} | BUY {res['buy_races']}R / SKIP {res['skip_races']}R "
        f"| 更新対象 {res.get('refreshed_races', 0)}R / 軽量再推論 {res.get('reinferred_races', 0)}R "
        f"/ 発走済ロック {res.get('locked_races', 0)}R "
        f"/ オッズ待ち {res.get('pending_odds_races', 0)}R "
        f"(実通信: {res['network_requests']}回) -> {res['predictions_path']}"
    )


@app.command("settle-performance")
def settle_performance(
    docs_dir: Optional[str] = typer.Option(None, "--docs-dir", help="JSON格納ディレクトリ（デフォルト: docs/）"),
) -> None:
    """【月曜結果精算】確定払戻金と predictions/win5 全5区分を照合し、performance_history.json を更新する。"""
    from pathlib import Path

    from jemi_yosou.export.performance_exporter import CATEGORY_SPECS, export_performance_history

    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    target_dir = Path(docs_dir) if docs_dir else settings.docs_dir_path

    res = export_performance_history(docs_dir=target_dir, repo=repo)

    tbl = Table(title="的中率・回収率 実績精算サマリー（全5区分）")
    tbl.add_column("買い目区分", style="cyan")
    tbl.add_column("購入R", justify="right")
    tbl.add_column("的中", justify="right")
    tbl.add_column("的中率", justify="right")
    tbl.add_column("総投資", justify="right")
    tbl.add_column("総払戻", justify="right")
    tbl.add_column("回収率", justify="right", style="bold")

    label_map = {c["key"]: c["label"] for c in CATEGORY_SPECS}
    for cat_spec in CATEGORY_SPECS:
        k = cat_spec["key"]
        s = res["category_summary"].get(k, {"buy_races": 0, "hit_races": 0, "stake_yen": 0, "return_yen": 0})
        buy = s["buy_races"]
        hit = s["hit_races"]
        stake = s["stake_yen"]
        ret = s["return_yen"]
        hr = (hit / buy * 100.0) if buy > 0 else 0.0
        roi = (ret / stake * 100.0) if stake > 0 else 0.0
        tbl.add_row(
            label_map[k],
            str(buy),
            str(hit),
            f"{hr:.1f}%",
            f"{stake:,}円",
            f"{ret:,}円",
            f"{roi:.1f}%",
        )
    console.print(tbl)
    console.print(
        f"[bold green]精算＆追記完了:[/bold green] "
        f"期間={res['date_range']} / 本番精算更新={res['settled_live_count']}区分 "
        f"({', '.join(res['settled_live_dates']) or '未確定'}) -> {res['output_path']}"
    )
    if res.get("race_results_path"):
        console.print(
            f"[bold green]レース結果JSON出力:[/bold green] "
            f"{res.get('race_results_count', 0)}R -> {res['race_results_path']}"
        )


def _parse_ym_tuple(value: str) -> tuple[int, int]:
    """'YYYY-MM' 形式を検証し (year, month) タプルへ変換する。"""
    raw = str(value or "").strip()
    parts = raw.split("-")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise typer.BadParameter(f"年月は YYYY-MM 形式で指定してください: {value}")
    y, m = int(parts[0]), int(parts[1])
    if not (2000 <= y <= 2100 and 1 <= m <= 12):
        raise typer.BadParameter(f"年月の範囲が不正です: {value}")
    return y, m


def _expand_month_range(start_ym: str, end_ym: str) -> list[tuple[int, int]]:
    sy, sm = _parse_ym_tuple(start_ym)
    ey, em = _parse_ym_tuple(end_ym)
    if (sy, sm) > (ey, em):
        raise typer.BadParameter("--start-month は --end-month 以下を指定してください。")
    out: list[tuple[int, int]] = []
    cy, cm = sy, sm
    while (cy, cm) <= (ey, em):
        out.append((cy, cm))
        cm += 1
        if cm > 12:
            cm = 1
            cy += 1
    return out


@app.command("backfill-month")
def backfill_month_cmd(
    months: Optional[list[str]] = typer.Option(
        None, "--month", "-m", help="対象年月（複数指定可: -m 2026-11 -m 2026-12）"
    ),
    start_month: Optional[str] = typer.Option(None, "--start-month", help="開始年月（YYYY-MM）"),
    end_month: Optional[str] = typer.Option(None, "--end-month", help="終了年月（YYYY-MM）"),
    min_race_num: int = typer.Option(1, "--min-race-num", help="収集開始レース番号（デフォルト1R）"),
    max_race_num: int = typer.Option(12, "--max-race-num", help="収集終了レース番号（デフォルト12R）"),
    include_past5: bool = typer.Option(False, "--past5/--no-past5", help="過去5走HTMLも同時取得（通常は不要）"),
    include_odds: bool = typer.Option(False, "--odds/--no-odds", help="確定オッズAPIも同時取得（通常は不要）"),
    profile: str = typer.Option(
        "backfill", "--profile", help="レート制御プロファイル（backfill / pedigree / default）"
    ),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="チェックポイントから中断再開する"),
    force: bool = typer.Option(False, "--force", help="完了済み月も強制的に再取得する"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """【M-1】指定年月の全レース結果を低速・レジューム・403サーキットブレーカー付きで分割収集する。"""
    from jemi_yosou.scraper.client import CircuitBreakerOpenError

    _configure_logging(verbose)
    ym_targets: list[tuple[int, int]] = []
    if months:
        for mv in months:
            ym_targets.append(_parse_ym_tuple(mv))
    elif start_month and end_month:
        ym_targets = _expand_month_range(start_month, end_month)
    else:
        raise typer.BadParameter("--month (-m) または --start-month / --end-month の両方を指定してください。")

    # 順序保持で重複除去
    ym_targets = list(dict.fromkeys(ym_targets))
    settings = load_settings()
    collector = NetkeibaCollector(settings, profile=profile)

    tbl = Table(title=f"月次バックフィル実行結果 ({min_race_num}R〜{max_race_num}R / profile={profile})")
    tbl.add_column("対象月", style="cyan")
    tbl.add_column("状態")
    tbl.add_column("処理日/全日", justify="right")
    tbl.add_column("保存R", justify="right", style="green")
    tbl.add_column("出走", justify="right")
    tbl.add_column("払戻", justify="right")
    tbl.add_column("WIN5", justify="right")
    tbl.add_column("通信/休止", justify="right")

    circuit_tripped = False
    for y, m in ym_targets:
        def _on_day(idx: int, total: int, d_str: str, summ: object) -> None:
            console.print(
                f"  [dim]{y:04d}-{m:02d} [{idx}/{total}] {d_str}: "
                f"races={getattr(summ, 'races_saved', 0)}, net={getattr(summ, 'network_requests', 0)}[/dim]"
            )

        res = collector.backfill_month(
            year=y,
            month=m,
            min_race_num=min_race_num,
            max_race_num=max_race_num,
            include_past5=include_past5,
            include_odds=include_odds,
            resume=resume,
            force=force,
            progress_cb=_on_day,
        )
        tbl.add_row(
            f"{y:04d}-{m:02d}",
            res.status,
            f"{res.dates_processed} (+{res.dates_skipped_resume}skip)/{res.dates_total}",
            str(res.races_saved),
            str(res.entries_saved),
            str(res.payouts_saved),
            str(res.win5_payouts_saved),
            f"{res.network_requests}/{res.batch_pauses}",
        )
        if res.circuit_breaker_tripped:
            circuit_tripped = True
            console.print(
                f"[bold red]403サーキットブレーカー作動 ({y:04d}-{m:02d}):[/bold red] {res.error_message}\n"
                "[yellow]チェックポイントを保存して安全停止しました。時間を空けて同じコマンドで再開できます。[/yellow]"
            )
            break

    console.print(tbl)
    if circuit_tripped:
        raise typer.Exit(code=CircuitBreakerOpenError.EXIT_CODE)


@app.command("collect-pedigree")
def collect_pedigree_cmd(
    tier: str = typer.Option("tier1", "--tier", help="取得優先度（tier1: 9R〜12R出走馬 / tier2 / all）"),
    limit: int = typer.Option(500, "--limit", help="1回の実行で取得する最大頭数"),
    min_race_date: Optional[str] = typer.Option(None, "--min-race-date", help="対象馬の最小出走日（YYYY-MM-DD）"),
    profile: str = typer.Option(
        "pedigree", "--profile", help="レート制御プロファイル（pedigree / backfill / default）"
    ),
    force_refresh: bool = typer.Option(False, "--force-refresh", help="キャッシュを無視して再取得する"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """【M-1】db.netkeiba.com から血統（父・母・母父・生年）を優先度順に安全バッチ取得する。"""
    from jemi_yosou.scraper.client import CircuitBreakerOpenError

    _configure_logging(verbose)
    settings = load_settings()
    collector = NetkeibaCollector(settings, profile=profile)
    before = collector.repo.get_pedigree_coverage()

    def _on_horse(idx: int, total: int, hid: str, info: dict) -> None:
        if idx % 10 == 0 or idx == total or idx == 1:
            console.print(
                f"  [dim][{idx}/{total}] {hid} {info.get('horse_name') or ''} "
                f"sire={info.get('sire') or '-'} damsire={info.get('damsire') or '-'} "
                f"saved={info.get('saved')}[/dim]"
            )

    res = collector.collect_pedigrees_batch(
        tier=tier,
        limit=limit,
        min_race_date=min_race_date,
        force_refresh=force_refresh,
        progress_cb=_on_horse,
    )
    after = collector.repo.get_pedigree_coverage()

    tbl = Table(title=f"血統バッチ収集結果 (tier={tier} / status={res.status})")
    tbl.add_column("項目", style="cyan")
    tbl.add_column("値", justify="right", style="green")
    tbl.add_row("今回対象 / 処理 / 更新", f"{res.targeted_horses} / {res.processed_horses} / {res.updated_horses}")
    tbl.add_row("血統表不在 / 失敗", f"{res.missing_blood_table} / {len(res.failed_horses)}")
    tbl.add_row("実通信 / キャッシュ / 休止", f"{res.network_requests} / {res.cache_hits} / {res.batch_pauses}")
    tbl.add_row(
        "全体取得済み（前 → 後）",
        f"{before['fetched_horses']} → {after['fetched_horses']} / {after['total_horses']}",
    )
    tbl.add_row(
        "Tier 1（9R〜12R）残数",
        f"{before['tier1_remaining']} → {after['tier1_remaining']} (母数 {after['tier1_total']})",
    )
    console.print(tbl)

    if res.circuit_breaker_tripped:
        console.print(
            f"[bold red]403サーキットブレーカー作動:[/bold red] {res.error_message}\n"
            "[yellow]取得済み分はDB保存済みです。時間を空けて同じコマンドで続きから再開できます。[/yellow]"
        )
        raise typer.Exit(code=CircuitBreakerOpenError.EXIT_CODE)


@app.command("backfill-status")
def backfill_status_cmd() -> None:
    """【M-1】DB件数・ラップ収録率・血統カバレッジ・バックフィル進捗チェックポイントを表示する。"""
    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    stats = repo.get_db_summary()
    lap = repo.get_lap_coverage()
    ped = repo.get_pedigree_coverage()
    cps = repo.list_checkpoints()

    summary_tbl = Table(title=f"M-1 データ基盤ステータス ({settings.db_file})")
    summary_tbl.add_column("指標", style="cyan")
    summary_tbl.add_column("値", justify="right", style="magenta")
    summary_tbl.add_row("races / race_entries", f"{stats['races']:,} / {stats['race_entries']:,}")
    summary_tbl.add_row(
        "horses / horse_past_runs / payouts",
        f"{stats['horses']:,} / {stats['horse_past_runs']:,} / {stats['payouts']:,}",
    )
    summary_tbl.add_row("期間", f"{stats['min_race_date']} 〜 {stats['max_race_date']}")
    if settings.db_file.exists():
        summary_tbl.add_row("DBファイルサイズ", f"{settings.db_file.stat().st_size / (1024 * 1024):.2f} MB")
    fin_r = lap["finished_races"]
    lap_pct = (lap["races_with_lap"] / fin_r * 100.0) if fin_r > 0 else 0.0
    summary_tbl.add_row("ラップ収録率 (前後3F)", f"{lap['races_with_lap']:,} / {fin_r:,} ({lap_pct:.1f}%)")
    summary_tbl.add_row("ペースラベル収録", f"{lap['races_with_pace_label']:,} / {fin_r:,}")
    tot_h = ped["total_horses"]
    ped_pct = (ped["fetched_horses"] / tot_h * 100.0) if tot_h > 0 else 0.0
    summary_tbl.add_row("血統取得済み（全体）", f"{ped['fetched_horses']:,} / {tot_h:,} ({ped_pct:.1f}%)")
    summary_tbl.add_row(
        "血統取得済み（Tier 1: 9R〜12R）",
        f"{ped['tier1_fetched']:,} / {ped['tier1_total']:,} (残 {ped['tier1_remaining']:,})",
    )
    console.print(summary_tbl)

    if cps:
        cp_tbl = Table(title="バックフィル・血統チェックポイント一覧")
        cp_tbl.add_column("task_key", style="cyan")
        cp_tbl.add_column("種別")
        cp_tbl.add_column("状態")
        cp_tbl.add_column("進捗", justify="right")
        cp_tbl.add_column("last_cursor")
        cp_tbl.add_column("error")
        for cp in cps:
            cp_tbl.add_row(
                str(cp["task_key"]),
                str(cp["task_type"]),
                str(cp["status"]),
                f"{cp['processed_items']}/{cp['total_items']}",
                str(cp["last_cursor"] or "-"),
                str(cp["error_message"] or "-"),
            )
        console.print(cp_tbl)
    else:
        console.print("[dim]チェックポイント記録はまだありません。[/dim]")


@app.command("backfill-reset")
def backfill_reset_cmd(
    task_key: Optional[str] = typer.Option(
        None, "--task-key", "-k", help="削除対象のチェックポイントキー（例: pedigree:tier1 / month:2026-11:1-12）"
    ),
    delete_all: bool = typer.Option(False, "--all", help="すべてのチェックポイントを削除する"),
) -> None:
    """【M-1】指定または全てのバックフィル・血統チェックポイントをリセットする（取得済みDBデータは保持）。"""
    if not task_key and not delete_all:
        raise typer.BadParameter("--task-key (-k) または --all を指定してください。")
    settings = load_settings()
    repo = DatabaseRepository(settings.db_file)
    deleted = repo.delete_checkpoint(task_key=task_key, delete_all=delete_all)
    target = task_key if task_key else "ALL"
    console.print(f"[bold green]チェックポイント削除完了:[/bold green] 対象={target} / 削除件数={deleted}件")


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8080, "--port"),
) -> None:
    """ローカルWebダッシュボード＆映像メモ管理APIサーバーを起動する。"""
    import uvicorn

    console.print(f"[cyan]ジェミ予想3 Webダッシュボードを起動します:[/cyan] http://{host}:{port}")
    uvicorn.run("jemi_yosou.api.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
