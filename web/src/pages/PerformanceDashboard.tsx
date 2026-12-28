import React, { useMemo, useState } from 'react'
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { CalendarRange, RotateCcw, TrendingUp, Undo2 } from 'lucide-react'
import type {
  BacktestReport,
  MarkDailyRecord,
  PerformanceCategorySpec,
  PerformanceDailyRecord,
  PerformanceHistoryDocument,
} from '../types'

interface Props {
  history: PerformanceHistoryDocument | null
  backtest: BacktestReport | null
}

const STORAGE_KEY_START_DATE = 'jemi3_performance_start_date'

const PRIMARY_KEYS = new Set(['quant_wide', 'sanrenpuku_form12'])
const MAIN_DUAL_KEYS = new Set(['wide_nagashi3', 'sanrenpuku_box5'])

const FALLBACK_CATEGORIES: PerformanceCategorySpec[] = [
  {
    key: 'quant_wide',
    label: '【主力①】★通常定量EV厳選（ワイド）',
    group: '主力ポートフォリオ（実戦推奨）',
    description: '実戦主力①（--buy-mode primary / ev_only 対象）：5,000回MC同時確率 × オッズ EV≧1.20 のワイド厳選',
  },
  {
    key: 'sanrenpuku_form12',
    label: '【主力②】3連複7頭12点フォーメーション（1,200円・EV≧1.15）',
    group: '主力ポートフォリオ（実戦推奨）',
    description: '実戦主力②：1頭目1位 / 2頭目2〜4位 / 3頭目2〜7位（100円×12点＝1,200円・EV≧1.15）',
  },
  {
    key: 'wide_nagashi3',
    label: '【補助①】ワイド ◎軸流し（死に票カット1〜3点・EV傾斜）',
    group: '標準補助枠（死に票カット・L4 MC統一）',
    description: '個別票EV≧1.10のみ残し上限付きハーフ・ケリー傾斜配分（L3上位4頭 × L4 MC 同時EV≧1.20）',
  },
  {
    key: 'sanrenpuku_box5',
    label: '【補助②】3連複5頭BOX（L4 MC選出・1,000円・EV≧1.10）',
    group: '標準補助枠（死に票カット・L4 MC統一）',
    description: 'L4 MC最終複勝上位5頭 × L4 MC（5,000回）同時EV≧1.10（100円×10点＝1,000円固定）',
  },
  {
    key: 'win5_middle',
    label: 'WIN5（ミドル最大32点）',
    group: '研究・参考枠（自動購入対象外）',
    description: 'Layer 4最終1着確率 大域最適化フォーメーション（参考・別枠購入）',
  },
  {
    key: 'quant_formation',
    label: '研究参考：通常定量EV厳選（3連複F）',
    group: '研究・参考枠（自動購入対象外）',
    description: '低的中率・回収率低迷のため研究参考枠へ降格（EV≧1.60・自動購入対象外）',
  },
  {
    key: 'upset_overlay',
    label: '研究参考：展開逆転穴（ヒモ・抑え）',
    group: '研究・参考枠（自動購入対象外）',
    description: '本番回収率0.0%のため研究参考枠へ降格（自動購入デフォルト除外）',
  },
]

function addDaysIso(dateStr: string, days: number): string {
  const parts = dateStr.split('-').map(Number)
  if (parts.length !== 3 || parts.some((n) => Number.isNaN(n))) return dateStr
  const d = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2] + days))
  return d.toISOString().slice(0, 10)
}

function readSavedStartDate(): string {
  try {
    return window.localStorage.getItem(STORAGE_KEY_START_DATE) || ''
  } catch {
    return ''
  }
}

function saveStartDate(val: string): void {
  try {
    if (val) {
      window.localStorage.setItem(STORAGE_KEY_START_DATE, val)
    } else {
      window.localStorage.removeItem(STORAGE_KEY_START_DATE)
    }
  } catch {
    // ignore storage quota errors
  }
}

function buildFallbackRecordsFromBacktest(backtest: BacktestReport | null): PerformanceDailyRecord[] {
  if (!backtest?.strategy_matrix?.length) return []
  const dms = backtest.walk_forward_summary?.dual_main_strategies
  const ps = backtest.walk_forward_summary?.primary_strategies
  let box5Thr = 1.1
  if (Array.isArray(dms)) {
    const found = dms.find(
      (x) => x.strategy === 'sanrenpuku_box5_ev' || x.strategy === 'sanrenpuku_box5_ev_l3_place',
    )
    if (found && typeof found.ev_threshold === 'number') box5Thr = found.ev_threshold
  } else if (
    !backtest.strategy_matrix.some(
      (s) =>
        (s.strategy === 'sanrenpuku_box5_ev' || s.strategy === 'sanrenpuku_box5_ev_l3_place') &&
        Math.abs(s.ev_threshold - 1.1) < 1e-6,
    )
  ) {
    box5Thr = 1.8
  }
  let wideEvThr = 1.2
  if (Array.isArray(ps)) {
    const found = ps.find((x) => x.strategy === 'wide_ev')
    if (found && typeof found.ev_threshold === 'number') wideEvThr = found.ev_threshold
  } else if (
    !backtest.strategy_matrix.some((s) => s.strategy === 'wide_ev' && Math.abs(s.ev_threshold - 1.2) < 1e-6) &&
    backtest.strategy_matrix.some((s) => s.strategy === 'wide_ev' && Math.abs(s.ev_threshold - 1.25) < 1e-6)
  ) {
    wideEvThr = 1.25
  }
  let form12Thr = 1.15
  if (Array.isArray(ps)) {
    const found = ps.find(
      (x) => x.strategy === 'sanrenpuku_form12_ev_l3_place' || x.strategy === 'sanrenpuku_form12_ev',
    )
    if (found && typeof found.ev_threshold === 'number') form12Thr = found.ev_threshold
  } else if (
    !backtest.strategy_matrix.some(
      (s) => s.strategy === 'sanrenpuku_form12_ev_l3_place' && Math.abs(s.ev_threshold - 1.15) < 1e-6,
    ) &&
    backtest.strategy_matrix.some(
      (s) => s.strategy === 'sanrenpuku_form12_ev_l3_place' && Math.abs(s.ev_threshold - 1.1) < 1e-6,
    )
  ) {
    form12Thr = 1.1
  }
  const hasL4Box5 = backtest.strategy_matrix.some(
    (s) => s.strategy === 'sanrenpuku_box5_ev' && Math.abs(s.ev_threshold - box5Thr) < 1e-6,
  )
  const mapping: Array<[string, string, number]> = [
    ['quant_wide', 'wide_ev', wideEvThr],
    ['sanrenpuku_form12', 'sanrenpuku_form12_ev_l3_place', form12Thr],
    ['wide_nagashi3', 'wide_nagashi3_ev', 1.2],
    ['sanrenpuku_box5', hasL4Box5 ? 'sanrenpuku_box5_ev' : 'sanrenpuku_box5_ev_l3_place', box5Thr],
    ['quant_formation', 'sanrenpuku_formation_ev', 1.6],
  ]
  const out: PerformanceDailyRecord[] = []
  for (const [catKey, strat, thr] of mapping) {
    const found = backtest.strategy_matrix.find(
      (s) => s.strategy === strat && Math.abs(s.ev_threshold - thr) < 1e-6,
    )
    if (!found) continue
    for (const pt of found.equity_curve || []) {
      out.push({
        date: pt.date,
        category: catKey,
        buy_races: pt.buy_races,
        hit_races: pt.hit_races,
        stake_yen: pt.stake_yen,
        return_yen: pt.return_yen,
        source: 'walk_forward_backtest',
        archive_file: 'backtest_report.json',
        model_version: backtest.model_version || backtest.schema_version,
      })
    }
  }
  return out
}

export const PerformanceDashboard: React.FC<Props> = ({ history, backtest }) => {
  const [startDate, setStartDate] = useState<string>(() => readSavedStartDate())
  const [selectedCategory, setSelectedCategory] = useState<string>('PRIMARY')
  const [markSourceFilter, setMarkSourceFilter] = useState<'ALL' | 'LIVE'>('ALL')
  const [statusNotice, setStatusNotice] = useState<string>('')

  const categories = useMemo<PerformanceCategorySpec[]>(() => {
    if (history?.categories?.length) return history.categories
    return FALLBACK_CATEGORIES
  }, [history])

  const allRecords = useMemo<PerformanceDailyRecord[]>(() => {
    if (history?.daily_records?.length) return history.daily_records
    return buildFallbackRecordsFromBacktest(backtest)
  }, [history, backtest])

  const allMarkRecords = useMemo<MarkDailyRecord[]>(() => {
    if (history?.mark_daily_records?.length) return history.mark_daily_records
    if (backtest?.mark_daily_records?.length) return backtest.mark_daily_records
    return []
  }, [history, backtest])

  const allDates = useMemo(() => {
    return Array.from(new Set(allRecords.map((r) => r.date))).sort()
  }, [allRecords])

  const earliestDate = allDates[0] || ''
  const latestDate = allDates[allDates.length - 1] || ''

  // startDate（YYYY-MM-DD）で非破壊フィルタ（元データは一切削除しない）
  const dateFilteredRecords = useMemo(() => {
    if (!startDate) return allRecords
    return allRecords.filter((r) => r.date >= startDate)
  }, [allRecords, startDate])

  // 買い目区分別の集計内訳
  const categoryBreakdown = useMemo(() => {
    return categories.map((cat) => {
      const rows = dateFilteredRecords.filter((r) => r.category === cat.key)
      const buyRaces = rows.reduce((a, r) => a + r.buy_races, 0)
      const hitRaces = rows.reduce((a, r) => a + r.hit_races, 0)
      const stakeYen = rows.reduce((a, r) => a + r.stake_yen, 0)
      const returnYen = rows.reduce((a, r) => a + r.return_yen, 0)
      const netProfit = returnYen - stakeYen
      const hitRate = buyRaces > 0 ? (hitRaces / buyRaces) * 100 : 0
      const roiPct = stakeYen > 0 ? (returnYen / stakeYen) * 100 : 0
      return {
        ...cat,
        buyRaces,
        hitRaces,
        hitRate,
        stakeYen,
        returnYen,
        netProfit,
        roiPct,
      }
    })
  }, [categories, dateFilteredRecords])

  const markBreakdown = useMemo(() => {
    const order = [
      { key: 'honmei', symbol: '◎', label: '本命', className: 'mark-honmei' },
      { key: 'taikou', symbol: '○', label: '対抗', className: 'mark-taikou' },
      { key: 'tanana', symbol: '▲', label: '単穴', className: 'mark-tanana' },
      { key: 'renshita1', symbol: '△1', label: '連下1', className: 'mark-renshita' },
      { key: 'renshita2', symbol: '△2', label: '連下2', className: 'mark-renshita' },
      { key: 'ana', symbol: '☆', label: '展開逆転穴', className: 'mark-ana' },
    ]
    const filtered = allMarkRecords.filter((r) => {
      if (startDate && r.date < startDate) return false
      if (markSourceFilter === 'LIVE' && r.source !== 'settled_live_prediction') return false
      return true
    })
    if (filtered.length > 0) {
      const agg = new Map<
        string,
        { races: number; winHits: number; placeHits: number; tanshoReturn: number; fukushoReturn: number }
      >()
      for (const r of filtered) {
        const cur = agg.get(r.mark) || {
          races: 0,
          winHits: 0,
          placeHits: 0,
          tanshoReturn: 0,
          fukushoReturn: 0,
        }
        cur.races += r.races
        cur.winHits += r.win_hits
        cur.placeHits += r.place_hits
        cur.tanshoReturn += r.tansho_return_yen
        cur.fukushoReturn += r.fukusho_return_yen
        agg.set(r.mark, cur)
      }
      return order.map((spec) => {
        const st = agg.get(spec.key) || {
          races: 0,
          winHits: 0,
          placeHits: 0,
          tanshoReturn: 0,
          fukushoReturn: 0,
        }
        const stake = st.races * 100
        return {
          ...spec,
          races: st.races,
          winHits: st.winHits,
          placeHits: st.placeHits,
          winRate: st.races > 0 ? (st.winHits / st.races) * 100 : 0,
          placeRate: st.races > 0 ? (st.placeHits / st.races) * 100 : 0,
          tanshoRoi: stake > 0 ? (st.tanshoReturn / stake) * 100 : 0,
          fukushoRoi: stake > 0 ? (st.fukushoReturn / stake) * 100 : 0,
        }
      })
    }
    if (markSourceFilter === 'ALL' && !startDate && backtest?.mark_accuracy?.length) {
      const byKey = new Map(backtest.mark_accuracy.map((m) => [m.key, m]))
      return order.map((spec) => {
        const m = byKey.get(spec.key)
        return {
          ...spec,
          races: m?.races || 0,
          winHits: m?.win_hits || 0,
          placeHits: m?.place_hits || 0,
          winRate: (m?.win_rate || 0) * 100,
          placeRate: (m?.place_rate || 0) * 100,
          tanshoRoi: m?.tansho_roi_pct || 0,
          fukushoRoi: m?.fukusho_roi_pct || 0,
        }
      })
    }
    return []
  }, [allMarkRecords, startDate, markSourceFilter, backtest])

  const liveMarkDaysCount = useMemo(() => {
    return new Set(
      allMarkRecords
        .filter((r) => r.source === 'settled_live_prediction' && (!startDate || r.date >= startDate))
        .map((r) => r.date),
    ).size
  }, [allMarkRecords, startDate])

  // 選択中区分（PRIMARY / MAIN_DUAL / ALL / 個別区分）で全体KPIと日別推移を集計
  const activeRecords = useMemo(() => {
    if (selectedCategory === 'ALL') return dateFilteredRecords
    if (selectedCategory === 'PRIMARY') {
      return dateFilteredRecords.filter((r) => PRIMARY_KEYS.has(r.category))
    }
    if (selectedCategory === 'MAIN_DUAL') {
      return dateFilteredRecords.filter((r) => MAIN_DUAL_KEYS.has(r.category))
    }
    return dateFilteredRecords.filter((r) => r.category === selectedCategory)
  }, [dateFilteredRecords, selectedCategory])

  const summary = useMemo(() => {
    const buyRaces = activeRecords.reduce((a, r) => a + r.buy_races, 0)
    const hitRaces = activeRecords.reduce((a, r) => a + r.hit_races, 0)
    const stakeYen = activeRecords.reduce((a, r) => a + r.stake_yen, 0)
    const returnYen = activeRecords.reduce((a, r) => a + r.return_yen, 0)
    const netProfit = returnYen - stakeYen
    const hitRate = buyRaces > 0 ? (hitRaces / buyRaces) * 100 : 0
    const roiPct = stakeYen > 0 ? (returnYen / stakeYen) * 100 : 0
    return { buyRaces, hitRaces, hitRate, stakeYen, returnYen, netProfit, roiPct }
  }, [activeRecords])

  const dailySeries = useMemo(() => {
    const byDate = new Map<
      string,
      {
        date: string
        buyRaces: number
        hitRaces: number
        stakeYen: number
        returnYen: number
        sources: Set<string>
        archives: Set<string>
        versions: Set<string>
      }
    >()
    for (const r of activeRecords) {
      const cur = byDate.get(r.date) || {
        date: r.date,
        buyRaces: 0,
        hitRaces: 0,
        stakeYen: 0,
        returnYen: 0,
        sources: new Set<string>(),
        archives: new Set<string>(),
        versions: new Set<string>(),
      }
      cur.buyRaces += r.buy_races
      cur.hitRaces += r.hit_races
      cur.stakeYen += r.stake_yen
      cur.returnYen += r.return_yen
      if (r.source) cur.sources.add(r.source)
      if (r.archive_file) cur.archives.add(r.archive_file)
      if (r.model_version) cur.versions.add(r.model_version)
      byDate.set(r.date, cur)
    }

    const sorted = Array.from(byDate.values()).sort((a, b) => a.date.localeCompare(b.date))
    let cumStake = 0
    let cumReturn = 0
    return sorted.map((d) => {
      cumStake += d.stakeYen
      cumReturn += d.returnYen
      const dayProfit = d.returnYen - d.stakeYen
      const cumProfit = cumReturn - cumStake
      const cumRoi = cumStake > 0 ? (cumReturn / cumStake) * 100 : 0
      const isLive = d.sources.has('settled_live_prediction')
      const provenanceTip = [
        `出典: ${isLive ? '本番確定精算' : 'WF検証'}`,
        d.archives.size ? `ファイル: ${Array.from(d.archives).join(', ')}` : '',
        d.versions.size ? `ver: ${Array.from(d.versions).join(', ')}` : '',
      ]
        .filter(Boolean)
        .join(' / ')
      return {
        date: d.date,
        buyRaces: d.buyRaces,
        hitRaces: d.hitRaces,
        stakeYen: d.stakeYen,
        returnYen: d.returnYen,
        isLive,
        provenanceTip,
        shortDate: d.date.slice(5),
        dayProfit,
        cumProfit,
        cumRoi: Number(cumRoi.toFixed(1)),
      }
    })
  }, [activeRecords])

  const handleStartDateChange = (nextDate: string) => {
    setStartDate(nextDate)
    saveStartDate(nextDate)
    if (nextDate) {
      setStatusNotice(`集計開始日を ${nextDate} に設定し、その日付以降の累計を再計算しました。`)
    } else {
      setStatusNotice('全期間の累計成績を復元しました。')
    }
  }

  const handleResetCumulative = () => {
    const confirmed = window.confirm(
      '累計成績をリセット（0件スタート）しますか？\n\n※元の実績データは消去されません。誤ってリセットしても「集計開始日」に日付を入力するか「全期間に戻す」ボタンでいつでも復元できます。',
    )
    if (!confirmed) return
    const todayIso = new Date().toISOString().slice(0, 10)
    const nextAfterLatest = latestDate ? addDaysIso(latestDate, 1) : todayIso
    const resetDate = nextAfterLatest >= todayIso ? nextAfterLatest : todayIso
    setStartDate(resetDate)
    saveStartDate(resetDate)
    setStatusNotice(
      `累計成績をリセットしました（集計開始日: ${resetDate}）。元データは保持されているため、日付指定または「全期間に戻す」でいつでも復元できます。`,
    )
  }

  const handleRestoreAll = () => {
    setStartDate('')
    saveStartDate('')
    setStatusNotice('集計開始日の指定を解除し、全期間の累計成績を復元しました。')
  }

  if (allRecords.length === 0) {
    return (
      <div className="panel empty-state">
        <p>集計対象の実績データ（performance_history.json / backtest_report.json）が見つかりません。</p>
      </div>
    )
  }

  const activeCategoryLabel =
    selectedCategory === 'PRIMARY'
      ? '★主力ポートフォリオ合算（EV厳選ワイド＋3連複7頭12点F）'
      : selectedCategory === 'MAIN_DUAL'
        ? '標準補助枠合算（ワイド死に票カット＋BOX5 L4 MC）'
        : selectedCategory === 'ALL'
          ? '全買い目区分 合計'
          : categories.find((c) => c.key === selectedCategory)?.label || selectedCategory

  return (
    <div>
      {/* 集計期間コントロール・累計リセット・日付指定復元バー */}
      <section className="panel perf-control-panel">
        <div className="panel-header" style={{ marginBottom: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <TrendingUp size={18} color="var(--accent-turf)" />
            <div>
              <h2 className="panel-title">的中率・回収率（累計成績トラッカー）</h2>
              <div className="section-sub">
                全データ期間: <span className="mono">{earliestDate || '-'} 〜 {latestDate || '-'}</span>（{allDates.length}
                開催日） / 集計対象: <strong>{activeCategoryLabel}</strong>
              </div>
            </div>
          </div>

          <div className="perf-actions">
            <div className="perf-date-field">
              <label htmlFor="perf-start-date" className="perf-date-label">
                <CalendarRange size={13} />
                集計開始日（復元指定）
              </label>
              <input
                id="perf-start-date"
                type="date"
                className="perf-date-input mono"
                value={startDate}
                onChange={(e) => handleStartDateChange(e.target.value)}
              />
            </div>

            <button
              id="btn-perf-restore-all"
              type="button"
              className="action-btn"
              onClick={handleRestoreAll}
              disabled={!startDate}
            >
              <Undo2 size={14} />
              全期間に戻す
            </button>

            <button
              id="btn-perf-reset"
              type="button"
              className="action-btn danger"
              onClick={handleResetCumulative}
            >
              <RotateCcw size={14} />
              累計リセット
            </button>
          </div>
        </div>

        {(startDate || statusNotice) && (
          <div className="perf-notice" role="status">
            <span>
              {statusNotice ||
                `集計開始日 ${startDate} 以降の成績を表示中です（元データは保持されています。「全期間に戻す」または日付変更で即座に復元できます）。`}
            </span>
          </div>
        )}

        {/* 買い目区分切替フィルタ */}
        <div className="pill-group" role="tablist" aria-label="買い目区分フィルタ">
          <button
            type="button"
            className={`pill-btn ${selectedCategory === 'PRIMARY' ? 'active' : ''}`}
            onClick={() => setSelectedCategory('PRIMARY')}
          >
            ★主力2本合算（EVワイド＋12点F）
          </button>
          <button
            type="button"
            className={`pill-btn ${selectedCategory === 'MAIN_DUAL' ? 'active' : ''}`}
            onClick={() => setSelectedCategory('MAIN_DUAL')}
          >
            補助枠2本合算（死に票カット＋BOX5）
          </button>
          {categories.map((cat) => (
            <button
              key={cat.key}
              type="button"
              className={`pill-btn ${selectedCategory === cat.key ? 'active' : ''}`}
              onClick={() => setSelectedCategory(cat.key)}
            >
              {cat.label}
            </button>
          ))}
          <button
            type="button"
            className={`pill-btn ${selectedCategory === 'ALL' ? 'active' : ''}`}
            onClick={() => setSelectedCategory('ALL')}
          >
            全区分合計
          </button>
        </div>
      </section>

      {/* メインKPIカード */}
      <div className="kpi-grid perf-kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">総購入 / 的中数</div>
          <div className="kpi-value mono">
            {summary.buyRaces.toLocaleString()} R{' '}
            <span style={{ fontSize: 15, color: 'var(--text-secondary)' }}>/ {summary.hitRaces} 的中</span>
          </div>
          <div className="kpi-sub">
            期間: {startDate ? `${startDate} 〜` : '全期間'}（{dailySeries.length}開催日）
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">的中率</div>
          <div className="kpi-value mono">{summary.hitRate.toFixed(1)} %</div>
          <div className="kpi-sub">
            {summary.hitRaces} / {summary.buyRaces} レース
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">総投資額 / 総払戻額</div>
          <div className="kpi-value mono" style={{ fontSize: 18 }}>
            {summary.stakeYen.toLocaleString()} 円
          </div>
          <div className="kpi-sub mono">払戻合計: {summary.returnYen.toLocaleString()} 円</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">回収率 (ROI)</div>
          <div className={`kpi-value mono ${summary.roiPct >= 100 ? 'positive' : ''}`}>
            {summary.roiPct.toFixed(1)} %
          </div>
          <div className="kpi-sub">{summary.roiPct >= 100 ? 'プラス収支圏内' : '100%ライン基準'}</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">純収支</div>
          <div className={`kpi-value mono ${summary.netProfit >= 0 ? 'positive' : 'negative'}`}>
            {summary.netProfit >= 0 ? '+' : ''}
            {summary.netProfit.toLocaleString()} 円
          </div>
          <div className="kpi-sub">払戻額 − 投資額</div>
        </div>
      </div>

      {/* 買い目区分別の成績内訳テーブル（3グループに明確区分） */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h3 className="panel-title">買い目区分別 成績内訳（標準メイン / EV厳選・新方式 / 参考・補助）</h3>
            <div className="section-sub">
              「標準購入対象（メイン2本立て）」と「★通常定量EV厳選（ワイド）」は別枠です。行をタップすると日別収支を絞り込みできます。
            </div>
          </div>
          <span className="section-sub">
            <span className="badge group-tag-main">標準購入</span>{' '}
            <span className="badge group-tag-ev">EV厳選・新方式</span>{' '}
            <span className="badge group-tag-aux">参考・補助</span>
          </span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>買い目区分</th>
                <th className="num-right">購入R</th>
                <th className="num-right">的中数</th>
                <th className="num-right">的中率</th>
                <th className="num-right">総投資額</th>
                <th className="num-right">総払戻額</th>
                <th className="num-right">回収率 (ROI)</th>
                <th className="num-right">純収支</th>
              </tr>
            </thead>
            <tbody>
              {[
                {
                  groupTitle: '① 標準購入対象（メイン2本立て：buy_sokupat_jemi3.py デフォルト対象）',
                  badgeClass: 'group-tag-main',
                  badgeLabel: '標準購入',
                  match: (k: string) => MAIN_DUAL_KEYS.has(k),
                },
                {
                  groupTitle: '② EV厳選・新方式（--buy-mode ev_only / both・--sanrenpuku-type form12 対象）',
                  badgeClass: 'group-tag-ev',
                  badgeLabel: 'EV厳選・新方式',
                  match: (k: string) => k === 'quant_wide' || k === 'sanrenpuku_form12',
                },
                {
                  groupTitle: '③ 参考・補助区分（展開逆転穴・3連複F・WIN5）',
                  badgeClass: 'group-tag-aux',
                  badgeLabel: '参考・補助',
                  match: (k: string) =>
                    !MAIN_DUAL_KEYS.has(k) && k !== 'quant_wide' && k !== 'sanrenpuku_form12',
                },
              ].map((grp) => {
                const grpRows = categoryBreakdown.filter((r) => grp.match(r.key))
                if (grpRows.length === 0) return null
                return (
                  <React.Fragment key={grp.groupTitle}>
                    <tr className="perf-group-row">
                      <td colSpan={8}>
                        <span className={`badge ${grp.badgeClass}`} style={{ marginRight: 6 }}>
                          {grp.badgeLabel}
                        </span>
                        <strong>{grp.groupTitle}</strong>
                      </td>
                    </tr>
                    {grpRows.map((row) => (
                      <tr
                        key={row.key}
                        className={
                          selectedCategory === row.key ||
                          (selectedCategory === 'MAIN_DUAL' && MAIN_DUAL_KEYS.has(row.key))
                            ? 'row-box5'
                            : row.key === 'quant_wide'
                              ? 'row-ev-wide'
                              : ''
                        }
                        style={{ cursor: 'pointer' }}
                        onClick={() => setSelectedCategory((cur) => (cur === row.key ? 'MAIN_DUAL' : row.key))}
                      >
                        <td>
                          <div style={{ fontWeight: 700, display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                            <span>{row.label}</span>
                            <span className={`badge ${grp.badgeClass}`} style={{ fontSize: 10 }}>
                              {grp.badgeLabel}
                            </span>
                          </div>
                          <div className="section-sub" style={{ whiteSpace: 'normal', maxWidth: 360 }}>
                            {row.description}
                          </div>
                        </td>
                        <td className="num-right mono">{row.buyRaces}</td>
                        <td className="num-right mono">{row.hitRaces}</td>
                        <td className="num-right mono">{row.hitRate.toFixed(1)}%</td>
                        <td className="num-right mono">{row.stakeYen.toLocaleString()}円</td>
                        <td className="num-right mono">{row.returnYen.toLocaleString()}円</td>
                        <td className={`num-right mono ${row.roiPct >= 100 ? 'ev-high' : ''}`}>
                          {row.roiPct.toFixed(1)}%
                        </td>
                        <td className={`num-right mono ${row.netProfit >= 0 ? 'ev-high' : 'risk-high'}`}>
                          {row.netProfit >= 0 ? '+' : ''}
                          {row.netProfit.toLocaleString()}円
                        </td>
                      </tr>
                    ))}
                  </React.Fragment>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* 予想印別 複勝率・成績内訳（◎・○・▲・△1・△2・☆） */}
      <section className="panel" aria-label="予想印別 複勝率・成績内訳">
        <div className="panel-header">
          <div>
            <h3 className="panel-title">予想印別 複勝率・成績内訳（◎・○・▲・△1・△2・☆）</h3>
            <div className="section-sub">
              JRA複勝基準（7頭以下2着内 / 8頭以上3着内・取消除外済） / 回収率は100円均等買い基準
            </div>
          </div>
          <div className="pill-group" role="tablist" aria-label="印別集計ソース切替">
            <button
              type="button"
              id="btn-mark-source-all"
              className={`pill-btn ${markSourceFilter === 'ALL' ? 'active' : ''}`}
              onClick={() => setMarkSourceFilter('ALL')}
            >
              全実績（WF+本番）
            </button>
            <button
              type="button"
              id="btn-mark-source-live"
              className={`pill-btn ${markSourceFilter === 'LIVE' ? 'active' : ''}`}
              onClick={() => setMarkSourceFilter('LIVE')}
            >
              本番確定のみ ({liveMarkDaysCount}日)
            </button>
          </div>
        </div>

        {markBreakdown.length === 0 ? (
          <div className="empty-state">
            <p>該当期間の印別実績データはまだありません。</p>
          </div>
        ) : (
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
                {markBreakdown.map((m) => (
                  <tr key={m.key} className={m.key === 'honmei' ? 'row-box5' : m.key === 'ana' ? 'row-upset' : ''}>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <span className={`mark-badge ${m.className}`}>{m.symbol}</span>
                        <span style={{ fontWeight: 700 }}>{m.label}</span>
                      </div>
                    </td>
                    <td className="num-right mono">{m.races}</td>
                    <td className="num-right mono">
                      {m.winHits} ({m.winRate.toFixed(1)}%)
                    </td>
                    <td>
                      <div className="place-rate-cell">
                        <div className="place-rate-bar-bg" aria-hidden="true">
                          <div
                            className="place-rate-bar-fill"
                            style={{ width: `${Math.min(100, Math.max(0, m.placeRate))}%` }}
                          />
                        </div>
                        <span className="mono place-rate-text">
                          <strong>{m.placeRate.toFixed(1)}%</strong> ({m.placeHits}/{m.races})
                        </span>
                      </div>
                    </td>
                    <td className={`num-right mono ${m.fukushoRoi >= 100 ? 'ev-high' : ''}`}>
                      {m.races > 0 ? `${m.fukushoRoi.toFixed(1)}%` : '-'}
                    </td>
                    <td className={`num-right mono ${m.tanshoRoi >= 100 ? 'ev-high' : ''}`}>
                      {m.races > 0 ? `${m.tanshoRoi.toFixed(1)}%` : '-'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 日別収支推移グラフ＆テーブル */}
      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">日別 収支・累計推移（{activeCategoryLabel}）</h3>
          <span className="section-sub">{dailySeries.length} 開催日分を表示</span>
        </div>

        {dailySeries.length === 0 ? (
          <div className="empty-state">
            <p>指定した集計開始日（{startDate}）以降の実績データはまだありません。</p>
            <p className="section-sub">
              過去の実績を確認・復元する場合は、上の「集計開始日」に過去の日付（例: {earliestDate}）を入力するか「全期間に戻す」を押してください。
            </p>
          </div>
        ) : (
          <>
            <div style={{ width: '100%', height: 260, marginBottom: 18 }}>
              <ResponsiveContainer width="100%" height={255}>
                <ComposedChart data={dailySeries} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="shortDate" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${(Number(v) / 1000).toFixed(0)}k`} />
                  <Tooltip
                    formatter={(val: unknown, name: string) => [
                      `${Number(val).toLocaleString()}円`,
                      name,
                    ]}
                    labelFormatter={(label) => `開催日: ${label}`}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />
                  <Bar dataKey="dayProfit" name="当日純収支" fill="#94a3b8" radius={[3, 3, 0, 0]} />
                  <Line
                    type="monotone"
                    dataKey="cumProfit"
                    name="累計純収支"
                    stroke="#1b6b47"
                    strokeWidth={2.5}
                    dot={{ r: 2.5 }}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>開催日</th>
                    <th className="num-right">購入R</th>
                    <th className="num-right">的中数</th>
                    <th className="num-right">投資額</th>
                    <th className="num-right">払戻額</th>
                    <th className="num-right">当日収支</th>
                    <th className="num-right">累計収支</th>
                    <th className="num-right">累計ROI</th>
                  </tr>
                </thead>
                <tbody>
                  {[...dailySeries].reverse().map((d) => (
                    <tr key={d.date} title={d.provenanceTip}>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        <span>{d.date}</span>{' '}
                        <span
                          className={`badge ${d.isLive ? 'badge-buy' : 'badge-pace-balanced'}`}
                          style={{ fontSize: 10, padding: '1px 5px', marginLeft: 4 }}
                        >
                          {d.isLive ? '本番' : 'WF'}
                        </span>
                      </td>
                      <td className="num-right mono">{d.buyRaces}</td>
                      <td className="num-right mono">{d.hitRaces}</td>
                      <td className="num-right mono">{d.stakeYen.toLocaleString()}円</td>
                      <td className="num-right mono">{d.returnYen.toLocaleString()}円</td>
                      <td className={`num-right mono ${d.dayProfit >= 0 ? 'ev-high' : 'risk-high'}`}>
                        {d.dayProfit >= 0 ? '+' : ''}
                        {d.dayProfit.toLocaleString()}円
                      </td>
                      <td className={`num-right mono ${d.cumProfit >= 0 ? 'ev-high' : 'risk-high'}`}>
                        {d.cumProfit >= 0 ? '+' : ''}
                        {d.cumProfit.toLocaleString()}円
                      </td>
                      <td className={`num-right mono ${d.cumRoi >= 100 ? 'ev-high' : ''}`}>
                        {d.cumRoi.toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>
    </div>
  )
}
