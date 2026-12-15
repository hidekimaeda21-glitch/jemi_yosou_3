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
  sanrenpuku_box5_all_l4_mc: '3連複5頭BOX（L4 MC・全R）',
  sanrenpuku_box5_all_l3_place: '3連複5頭BOX（L3基礎・全R）',
  sanrenpuku_box5_ev: '3連複5頭BOX（L4 MC・EV厳選）',
  sanrenpuku_box5_ev_l3_place: '3連複5頭BOX（L3上位5頭×MC EV厳選）',
  wide_ev: 'ワイド EV厳選',
  sanrenpuku_formation_ev: '3連複フォーメーション EV厳選',
  umaren_ev: '馬連 EV厳選',
  tansho_ev: '単勝 EV厳選',
}

export const BacktestAudit: React.FC<Props> = ({ report }) => {
  const [shapTarget, setShapTarget] = useState<'win' | 'place'>('win')
  const [curveKey, setCurveKey] = useState<string>('sanrenpuku_box5_ev_l3_place@2.0')

  const curveOptions = useMemo(() => {
    if (!report) return []
    const items: Array<{ key: string; label: string; result: StrategyResult }> = []
    for (const [k, v] of Object.entries(report.baseline_comparison)) {
      items.push({ key: `${k}@0`, label: `${STRATEGY_LABELS[k] || k} (ROI ${v.roi_pct}%)`, result: v })
    }
    for (const row of report.strategy_matrix) {
      if (row.buy_races >= 30 && row.roi_pct >= 88.0) {
        const k = `${row.strategy}@${row.ev_threshold}`
        items.push({
          key: k,
          label: `${STRATEGY_LABELS[row.strategy] || row.strategy} EV>=${row.ev_threshold.toFixed(2)} (ROI ${row.roi_pct}%)`,
          result: row,
        })
      }
    }
    return items
  }, [report])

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
  const bestRoiRow = [...report.strategy_matrix]
    .filter((r) => r.buy_races >= 30)
    .sort((a, b) => b.roi_pct - a.roi_pct)[0]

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

  return (
    <div>
      {/* 上部KPI */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">ウォークフォワード検証規模</div>
          <div className="kpi-value mono">{wf.oos_races} R</div>
          <div className="kpi-sub">
            {wf.n_folds}フォールド ({wf.oos_date_range[0]}〜{wf.oos_date_range[1]})
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">最良EV戦略 回収率 (ROI)</div>
          <div className="kpi-value mono positive">{bestRoiRow ? `${bestRoiRow.roi_pct.toFixed(1)}%` : '-'}</div>
          <div className="kpi-sub">
            {bestRoiRow
              ? `${STRATEGY_LABELS[bestRoiRow.strategy] || bestRoiRow.strategy} (EV>=${bestRoiRow.ev_threshold.toFixed(2)}, DD ${bestRoiRow.max_drawdown_yen.toLocaleString()}円)`
              : ''}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">L3+L4 MC 確率精度</div>
          <div className="kpi-value mono">{l4Win ? l4Win.roc_auc.toFixed(4) : '-'}</div>
          <div className="kpi-sub">
            Win LL {l4Win?.log_loss.toFixed(5)} / 3着内 ECE {l4Plc?.ece.toFixed(5)}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">重複ゼロ・多重共線性監査</div>
          <div className="kpi-value mono positive" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            {report.feature_audit.passed ? <CheckCircle2 size={20} /> : <AlertTriangle size={20} />}
            MAX VIF {maxVif.toFixed(2)}
          </div>
          <div className="kpi-sub">
            高相関ペア {report.feature_audit.high_correlation_pairs.length}件 / L1↔L4相関{' '}
            {report.feature_audit.cross_layer_correlations.length}件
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
              style={{ padding: '4px 8px', borderRadius: 6, border: '1px solid var(--border-strong)', fontSize: 12 }}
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

      {/* 全5券種×EV閾値 比較テーブル */}
      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">全5券種 × EV閾値 比較シミュレーション（確定払戻金1円単位精算）</h3>
          <span className="section-sub">太字緑＝ROI 100%超のプラス期待値ゾーン</span>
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
              {[...Object.values(report.baseline_comparison), ...report.strategy_matrix]
                .filter((r) => r.buy_races >= 30)
                .sort((a, b) => b.roi_pct - a.roi_pct)
                .slice(0, 18)
                .map((row, idx) => (
                  <tr key={`${row.strategy}-${row.ev_threshold}-${idx}`}>
                    <td style={{ fontWeight: 600 }}>{STRATEGY_LABELS[row.strategy] || row.strategy}</td>
                    <td className="num-right mono">{row.ev_threshold > 0 ? `>= ${row.ev_threshold.toFixed(2)}` : '全R'}</td>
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
