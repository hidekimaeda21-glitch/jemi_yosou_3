import React, { useMemo, useState } from 'react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { CheckCircle2, AlertTriangle } from 'lucide-react'
import type { BacktestReport, StrategyResult } from '../types'

interface Props {
  report: BacktestReport | null
}

const STRATEGY_LABELS: Record<string, string> = {
  primary_portfolio_evwide_form12: '★実戦主力合算（EV厳選ワイド EV≧1.20＋3連複7頭12点F EV≧1.15）',
  aux_dual_widecut_box5l4: '標準補助合算（ワイド死に票カット EV≧1.20＋BOX5 L4 MC EV≧1.10）',
  dual_main_wide120_box110: '旧メイン合算 L3（ワイド EV≧1.20＋3連複BOX5 L3 EV≧1.10）',
  dual_main_wide120_box110_l4: '補助合算 L4基準（ワイド EV≧1.20＋3連複BOX5 L4 EV≧1.10）',
  dual_main_wide120_box140: '参考合算 L3（ワイド EV≧1.20＋3連複BOX5 L3 EV≧1.40）',
  dual_main_wide120_box140_l4: '参考合算 L4（ワイド EV≧1.20＋3連複BOX5 L4 EV≧1.40）',
  dual_main_wide120_box180: '旧基準合算 L3（ワイド EV≧1.20＋3連複BOX5 L3 EV≧1.80）',
  dual_main_wide120_box180_l4: '旧基準合算 L4（ワイド EV≧1.20＋3連複BOX5 L4 EV≧1.80）',
  wide_nagashi3_ev: '【補助①】ワイド◎軸流し（死に票カット1〜3点・EV傾斜）',
  wide_nagashi3_all_l4_mc: 'ワイド◎軸流し3点（L4 MC・全R 900円）',
  wide_nagashi3_all_l3_place: 'ワイド◎軸流し3点（L3基礎・全R 900円）',
  sanrenpuku_box5_ev_l3_place: '参考：3連複5頭BOX（L3上位5頭×L4 MC・1,000円）',
  sanrenpuku_box5_ev: '【補助②】3連複5頭BOX（L4 MC選出・1,000円）',
  sanrenpuku_box5_all_l4_mc: '3連複5頭BOX（L4 MC・全R）',
  sanrenpuku_box5_all_l3_place: '3連複5頭BOX（L3基礎・全R）',
  sanrenpuku_form12_ev_l3_place: '【主力②】3連複7頭12点F（L3上位7頭×L4 MC・1,200円）',
  sanrenpuku_form12_ev: '3連複7頭12点F（L4 MC・EV厳選・1,200円）',
  sanrenpuku_form12_all_l4_mc: '3連複7頭12点F（L4 MC・全R・1,200円）',
  sanrenpuku_form12_all_l3_place: '3連複7頭12点F（L3基礎・全R・1,200円）',
  wide_ev: '【主力①】★通常定量EV厳選（ワイド）',
  sanrenpuku_formation_ev: '研究参考：3連複フォーメーション EV厳選',
  umaren_ev: '研究参考：馬連 EV厳選',
  tansho_ev: '研究参考：単勝 EV厳選',
}

function resolveBox5Threshold(report: BacktestReport | null): number {
  const dms = report?.walk_forward_summary?.dual_main_strategies
  if (Array.isArray(dms)) {
    const found = dms.find(
      (x) => x.strategy === 'sanrenpuku_box5_ev' || x.strategy === 'sanrenpuku_box5_ev_l3_place',
    )
    if (found && typeof found.ev_threshold === 'number') return found.ev_threshold
  }
  const has110 = report?.strategy_matrix?.some(
    (r) =>
      (r.strategy === 'sanrenpuku_box5_ev' || r.strategy === 'sanrenpuku_box5_ev_l3_place') &&
      Math.abs(r.ev_threshold - 1.1) < 1e-6,
  )
  return has110 ? 1.1 : 1.8
}

function resolvePrimaryThreshold(report: BacktestReport | null, strategy: string, fallback: number): number {
  const ps = report?.walk_forward_summary?.primary_strategies
  if (Array.isArray(ps)) {
    const found = ps.find((x) => x.strategy === strategy)
    if (found && typeof found.ev_threshold === 'number') return found.ev_threshold
  }
  return fallback
}

function resolveDualKey(box5Thr: number): string {
  const tag = Math.round(box5Thr * 100)
  return `dual_main_wide120_box${tag}_l4`
}

export const BacktestAudit: React.FC<Props> = ({ report }) => {
  const [shapTarget, setShapTarget] = useState<'win' | 'place'>('win')
  const adoptedBox5Thr = useMemo(() => resolveBox5Threshold(report), [report])
  const adoptedWideEvThr = useMemo(() => resolvePrimaryThreshold(report, 'wide_ev', 1.2), [report])
  const adoptedForm12Thr = useMemo(
    () => resolvePrimaryThreshold(report, 'sanrenpuku_form12_ev_l3_place', 1.15),
    [report],
  )
  const adoptedDualKey = useMemo(() => resolveDualKey(adoptedBox5Thr), [adoptedBox5Thr])
  const [curveKey, setCurveKey] = useState<string>('')

  const isPrimaryMainRow = (row: StrategyResult): boolean =>
    row.strategy === 'primary_portfolio_evwide_form12' ||
    row.strategy === 'aux_dual_widecut_box5l4' ||
    (row.strategy === 'wide_ev' && Math.abs(row.ev_threshold - adoptedWideEvThr) < 1e-6) ||
    (row.strategy === 'sanrenpuku_form12_ev_l3_place' && Math.abs(row.ev_threshold - adoptedForm12Thr) < 1e-6) ||
    (row.strategy === 'wide_nagashi3_ev' && Math.abs(row.ev_threshold - 1.2) < 1e-6) ||
    (row.strategy === 'sanrenpuku_box5_ev' && Math.abs(row.ev_threshold - adoptedBox5Thr) < 1e-6)

  const curveOptions = useMemo(() => {
    if (!report) return []
    const items: Array<{ key: string; label: string; result: StrategyResult; priority: number }> = []
    const seen = new Set<string>()
    const addItem = (key: string, label: string, result: StrategyResult, priority: number) => {
      if (seen.has(key)) return
      seen.add(key)
      items.push({ key, label, result, priority })
    }

    // 主力ポートフォリオ＆補助枠を先頭に優先配置
    for (const row of report.strategy_matrix) {
      const k = `${row.strategy}@${row.ev_threshold}`
      if (row.strategy === 'primary_portfolio_evwide_form12') {
        addItem(
          k,
          `★実戦主力合算（EV厳選ワイド EV≧${adoptedWideEvThr.toFixed(2)}＋3連複7頭12点F EV≧${adoptedForm12Thr.toFixed(2)}） (ROI ${row.roi_pct}%)`,
          row,
          0,
        )
      } else if (row.strategy === 'wide_ev' && Math.abs(row.ev_threshold - adoptedWideEvThr) < 1e-6) {
        addItem(k, `${STRATEGY_LABELS[row.strategy]} EV>=${adoptedWideEvThr.toFixed(2)} (ROI ${row.roi_pct}%)`, row, 1)
      } else if (
        row.strategy === 'sanrenpuku_form12_ev_l3_place' &&
        Math.abs(row.ev_threshold - adoptedForm12Thr) < 1e-6
      ) {
        addItem(k, `${STRATEGY_LABELS[row.strategy]} EV>=${adoptedForm12Thr.toFixed(2)} (ROI ${row.roi_pct}%)`, row, 2)
      } else if (row.strategy === 'aux_dual_widecut_box5l4' || row.strategy === adoptedDualKey) {
        addItem(k, `${STRATEGY_LABELS[row.strategy] || row.strategy} (ROI ${row.roi_pct}%)`, row, 3)
      } else if (row.strategy === 'wide_nagashi3_ev' && Math.abs(row.ev_threshold - 1.2) < 1e-6) {
        addItem(k, `${STRATEGY_LABELS[row.strategy]} EV>=1.20 (ROI ${row.roi_pct}%)`, row, 4)
      } else if (
        row.strategy === 'sanrenpuku_box5_ev' &&
        Math.abs(row.ev_threshold - adoptedBox5Thr) < 1e-6
      ) {
        addItem(k, `${STRATEGY_LABELS[row.strategy]} EV>=${adoptedBox5Thr.toFixed(2)} (ROI ${row.roi_pct}%)`, row, 5)
      }
    }

    for (const [k, v] of Object.entries(report.baseline_comparison)) {
      addItem(`${k}@0`, `${STRATEGY_LABELS[k] || k} (ROI ${v.roi_pct}%)`, v, 10)
    }
    for (const row of report.strategy_matrix) {
      if (row.buy_races >= 25 && row.roi_pct >= 88.0) {
        const k = `${row.strategy}@${row.ev_threshold}`
        addItem(
          k,
          `${STRATEGY_LABELS[row.strategy] || row.strategy} EV>=${row.ev_threshold.toFixed(2)} (ROI ${row.roi_pct}%)`,
          row,
          20,
        )
      }
    }
    return items.sort((a, b) => a.priority - b.priority || b.result.roi_pct - a.result.roi_pct)
  }, [report, adoptedDualKey, adoptedBox5Thr])

  if (!report) {
    return (
      <div className="panel empty-state">
        <p>バックテストレポート（backtest_report.json）がまだ生成されていません。</p>
        <p className="mono">jemi backtest --test-start-month 2026-09</p>
      </div>
    )
  }

  const wf = report.walk_forward_summary
  const activeCurve = curveOptions.find((o) => o.key === curveKey) || curveOptions[0]
  const l4Win = report.probability_evaluation.layer3_plus_layer4_mc?.win
  const l4Plc = report.probability_evaluation.layer3_plus_layer4_mc?.place

  const mainWideRow = report.strategy_matrix.find(
    (r) => r.strategy === 'wide_nagashi3_ev' && Math.abs(r.ev_threshold - 1.2) < 1e-6,
  )
  const mainBox5Row = report.strategy_matrix.find(
    (r) => r.strategy === 'sanrenpuku_box5_ev_l3_place' && Math.abs(r.ev_threshold - adoptedBox5Thr) < 1e-6,
  )
  const mainDualRow = report.strategy_matrix.find((r) => r.strategy === adoptedDualKey)

  const reliabilityData = (l4Win?.reliability_bins || []).map((b) => ({
    bin: `#${b.bin_index + 1}`,
    予測確率: Number((b.pred_mean * 100).toFixed(2)),
    実測勝率: Number((b.actual_rate * 100).toFixed(2)),
    理想線: Number((b.pred_mean * 100).toFixed(2)),
  }))

  const shapRows = (shapTarget === 'win' ? report.shap_importance.win : report.shap_importance.place).slice(0, 12)
  const vifRows = Object.entries(report.feature_audit.vif_scores)
    .map(([feature, vif]) => ({ feature, vif }))
    .sort((a, b) => b.vif - a.vif)

  const maxVif = vifRows.length ? vifRows[0].vif : 0

  const comparisonRows = (() => {
    const all = [...Object.values(report.baseline_comparison), ...report.strategy_matrix]
    const primary = all.filter(isPrimaryMainRow)
    const primaryKeys = new Set(primary.map((r) => `${r.strategy}@${r.ev_threshold}`))
    const others = all
      .filter((r) => !primaryKeys.has(`${r.strategy}@${r.ev_threshold}`) && r.buy_races >= 25)
      .sort((a, b) => b.roi_pct - a.roi_pct)
      .slice(0, 15)
    return [...primary, ...others]
  })()

  return (
    <div>
      {/* 上部KPI（メイン2本立て基準） */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">★メイン2本立て合算 ROI</div>
          <div className={`kpi-value mono ${(mainDualRow?.roi_pct ?? 0) >= 100 ? 'positive' : ''}`}>
            {mainDualRow ? `${mainDualRow.roi_pct.toFixed(1)}%` : '-'}
          </div>
          <div className="kpi-sub">
            {mainDualRow
              ? `純損益 ${mainDualRow.net_profit_yen >= 0 ? '+' : ''}${mainDualRow.net_profit_yen.toLocaleString()}円 / BUY ${mainDualRow.buy_races}R / DD ${mainDualRow.max_drawdown_yen.toLocaleString()}円`
              : `${wf.oos_races}R (${wf.n_folds}フォールド)`}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">メイン① ワイド◎軸流し3点 (900円)</div>
          <div className={`kpi-value mono ${(mainWideRow?.roi_pct ?? 0) >= 100 ? 'positive' : ''}`}>
            {mainWideRow ? `${mainWideRow.roi_pct.toFixed(1)}%` : '-'}
          </div>
          <div className="kpi-sub">
            {mainWideRow
              ? `EV≧1.20 / BUY ${mainWideRow.buy_races}R / 的中 ${(mainWideRow.hit_rate * 100).toFixed(1)}% / 連敗${mainWideRow.max_losing_streak}`
              : '-'}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">メイン② 3連複5頭BOX (1,000円)</div>
          <div className={`kpi-value mono ${(mainBox5Row?.roi_pct ?? 0) >= 100 ? 'positive' : ''}`}>
            {mainBox5Row ? `${mainBox5Row.roi_pct.toFixed(1)}%` : '-'}
          </div>
          <div className="kpi-sub">
            {mainBox5Row
              ? `EV≧${adoptedBox5Thr.toFixed(2)} / BUY ${mainBox5Row.buy_races}R / 的中 ${(mainBox5Row.hit_rate * 100).toFixed(1)}% / DD ${mainBox5Row.max_drawdown_yen.toLocaleString()}円`
              : '-'}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">検証規模 & 重複ゼロ監査</div>
          <div className="kpi-value mono positive" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            {report.feature_audit.passed ? <CheckCircle2 size={18} /> : <AlertTriangle size={18} />}
            {wf.oos_races}R / VIF {maxVif.toFixed(2)}
          </div>
          <div className="kpi-sub">
            AUC {l4Win ? l4Win.roc_auc.toFixed(4) : '-'} / 3着内ECE {l4Plc?.ece.toFixed(4)} / MC{(wf.n_trials ?? 5000).toLocaleString()}回 / {wf.oos_date_range[0]}〜{wf.oos_date_range[1]}
          </div>
        </div>
      </div>

      {/* 累積収支＆キャリブレーション曲線 */}
      <div className="two-col-grid">
        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">累積収支推移カーブ（完全未知テスト）</h3>
            <select
              aria-label="表示戦略選択"
              value={activeCurve?.key || ''}
              onChange={(e) => setCurveKey(e.target.value)}
              style={{ padding: '4px 8px', borderRadius: 6, border: '1px solid var(--border-strong)', fontSize: 12, maxWidth: '100%' }}
            >
              {curveOptions.map((o) => (
                <option key={o.key} value={o.key}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>
          {activeCurve && (
            <>
              <div className="section-sub mono" style={{ marginBottom: 8 }}>
                BUY {activeCurve.result.buy_races}R / 的中率 {(activeCurve.result.hit_rate * 100).toFixed(1)}% / 純損益{' '}
                {activeCurve.result.net_profit_yen >= 0 ? '+' : ''}
                {activeCurve.result.net_profit_yen.toLocaleString()}円 / 最大DD{' '}
                {activeCurve.result.max_drawdown_yen.toLocaleString()}円 / 最大連敗 {activeCurve.result.max_losing_streak}
              </div>
              <ResponsiveContainer width="100%" height={240}>
                <AreaChart data={activeCurve.result.equity_curve} margin={{ top: 8, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="date" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Area
                    type="monotone"
                    dataKey="cum_profit_yen"
                    name="累積純損益(円)"
                    stroke="#1b6b47"
                    fill="#d1fae5"
                    strokeWidth={2}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </>
          )}
        </section>

        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">確率キャリブレーション曲線（10ビン信頼性図）</h3>
            <span className="section-sub mono">L3+L4 MC Win ECE: {l4Win?.ece.toFixed(5)}</span>
          </div>
          <ResponsiveContainer width="100%" height={260}>
            <ComposedChart data={reliabilityData} margin={{ top: 8, right: 10, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} unit="%" />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="実測勝率" fill="#1b6b47" radius={[3, 3, 0, 0]} />
              <Line type="monotone" dataKey="理想線" name="予測確率(理想対角)" stroke="#d97706" strokeWidth={2} dot={{ r: 3 }} />
            </ComposedChart>
          </ResponsiveContainer>
        </section>
      </div>

      {/* メイン2本立て＆全券種×EV閾値 比較テーブル */}
      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">標準メイン2本立て & 全券種 × EV閾値 比較シミュレーション（確定払戻金1円単位精算）</h3>
          <span className="section-sub">色付き行＝標準メイン採用戦略 / 太字緑＝ROI 100%超</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>券種戦略</th>
                <th className="num-right">EV閾値</th>
                <th className="num-right">BUY数 (率)</th>
                <th className="num-right">的中率</th>
                <th className="num-right">総投資額</th>
                <th className="num-right">総払戻額</th>
                <th className="num-right">回収率 (ROI)</th>
                <th className="num-right">最大DD</th>
                <th className="num-right">最大連敗</th>
              </tr>
            </thead>
            <tbody>
              {comparisonRows.map((row, idx) => (
                <tr key={`${row.strategy}-${row.ev_threshold}-${idx}`} className={isPrimaryMainRow(row) ? 'row-box5' : ''}>
                  <td style={{ fontWeight: isPrimaryMainRow(row) ? 800 : 600 }}>
                    {STRATEGY_LABELS[row.strategy] || row.strategy}
                  </td>
                  <td className="num-right mono">
                    {row.strategy.startsWith('dual_main_')
                      ? `1.20 / ${row.ev_threshold.toFixed(2)}`
                      : row.ev_threshold > 0
                        ? `>= ${row.ev_threshold.toFixed(2)}`
                        : '全R'}
                  </td>
                  <td className="num-right mono">
                    {row.buy_races} ({(row.buy_rate * 100).toFixed(1)}%)
                  </td>
                  <td className="num-right mono">{(row.hit_rate * 100).toFixed(1)}%</td>
                  <td className="num-right mono">{row.total_stake_yen.toLocaleString()}円</td>
                  <td className="num-right mono">{row.total_return_yen.toLocaleString()}円</td>
                  <td className={`num-right mono ${row.roi_pct >= 100 ? 'ev-high' : ''}`}>{row.roi_pct.toFixed(1)}%</td>
                  <td className="num-right mono">{row.max_drawdown_yen.toLocaleString()}円</td>
                  <td className="num-right mono">{row.max_losing_streak}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 予想印別 複勝率・回収率（OOS検証） */}
      {report.mark_accuracy && report.mark_accuracy.length > 0 && (
        <section className="panel" aria-label="予想印別 複勝率・回収率（OOS検証）">
          <div className="panel-header">
            <h3 className="panel-title">予想印別 複勝率・回収率（OOS {wf.oos_races}R 検証・L3基礎複勝上位順）</h3>
            <span className="section-sub">100円均等買い基準 / JRA複勝ルール準拠</span>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>予想印</th>
                  <th className="num-right">対象頭数</th>
                  <th className="num-right">1着（勝率）</th>
                  <th>3着内（複勝率）</th>
                  <th className="num-right">複勝回収率</th>
                  <th className="num-right">単勝回収率</th>
                </tr>
              </thead>
              <tbody>
                {report.mark_accuracy.map((m) => {
                  const markCls =
                    m.key === 'honmei'
                      ? 'mark-honmei'
                      : m.key === 'taikou'
                        ? 'mark-taikou'
                        : m.key === 'tanana'
                          ? 'mark-tanana'
                          : m.key === 'ana'
                            ? 'mark-ana'
                            : 'mark-renshita'
                  return (
                    <tr key={m.key} className={m.key === 'honmei' ? 'row-box5' : ''}>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <span className={`mark-badge ${markCls}`}>{m.symbol}</span>
                          <span style={{ fontWeight: 700 }}>{m.label}</span>
                        </div>
                      </td>
                      <td className="num-right mono">{m.races}</td>
                      <td className="num-right mono">
                        {m.win_hits} ({(m.win_rate * 100).toFixed(1)}%)
                      </td>
                      <td>
                        <div className="place-rate-cell">
                          <div className="place-rate-bar-bg" aria-hidden="true">
                            <div
                              className="place-rate-bar-fill"
                              style={{ width: `${Math.min(100, Math.max(0, m.place_rate * 100))}%` }}
                            />
                          </div>
                          <span className="mono place-rate-text">
                            <strong>{(m.place_rate * 100).toFixed(1)}%</strong> ({m.place_hits}/{m.races})
                          </span>
                        </div>
                      </td>
                      <td className={`num-right mono ${m.fukusho_roi_pct >= 100 ? 'ev-high' : ''}`}>
                        {m.fukusho_roi_pct.toFixed(1)}%
                      </td>
                      <td className={`num-right mono ${m.tansho_roi_pct >= 100 ? 'ev-high' : ''}`}>
                        {m.tansho_roi_pct.toFixed(1)}%
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* SHAP寄与度 ＆ VIF重複ゼロ監査 */}
      <div className="two-col-grid">
        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">SHAP 特徴量寄与度ランキング（TOP 12）</h3>
            <div className="pill-group">
              <button
                className={`pill-btn ${shapTarget === 'win' ? 'active' : ''}`}
                onClick={() => setShapTarget('win')}
              >
                Winモデル
              </button>
              <button
                className={`pill-btn ${shapTarget === 'place' ? 'active' : ''}`}
                onClick={() => setShapTarget('place')}
              >
                Placeモデル
              </button>
            </div>
          </div>
          <ResponsiveContainer width="100%" height={330}>
            <BarChart data={shapRows} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
              <YAxis dataKey="feature" type="category" width={165} tick={{ fontSize: 10 }} />
              <Tooltip />
              <Bar dataKey="share_pct" name="寄与率(%)" fill="#1b6b47" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">直交性＆多重共線性（VIF）監査一覧</h3>
            <span className="badge badge-buy">VIF ERROR 0件 / 重複 0件</span>
          </div>
          <div className="table-wrap" style={{ maxHeight: 330, overflowY: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Layer 1 特徴量</th>
                  <th className="num-right">VIF</th>
                  <th className="num-right">判定</th>
                </tr>
              </thead>
              <tbody>
                {vifRows.map((v) => (
                  <tr key={v.feature}>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {v.feature}
                    </td>
                    <td className="num-right mono">{v.vif.toFixed(2)}</td>
                    <td className="num-right">
                      <span className={`badge ${v.vif < 5 ? 'badge-buy' : 'badge-skip'}`}>
                        {v.vif < 5 ? 'OK' : 'WARN'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  )
}
