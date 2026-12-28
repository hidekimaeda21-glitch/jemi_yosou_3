import React, { useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  ChevronLeft,
  ChevronRight,
  Clock,
  Filter,
  History,
  Lock,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import type {
  BetTicket,
  BacktestReport,
  PerformanceHistoryDocument,
  PredictionsDocument,
  RaceBetSettlementItem,
  RacePrediction,
  RaceResultEntry,
  RaceResultsDocument,
} from '../types'
import { PaceMapSvg } from '../components/PaceMapSvg'
import { computeRaceMarks, type HorseMarkEntry } from '../utils/horseMarks'

interface Props {
  data: PredictionsDocument | null
  performance?: PerformanceHistoryDocument | null
  backtest?: BacktestReport | null
  raceResults?: RaceResultsDocument | null
  onRefreshOdds: () => Promise<void>
  refreshing: boolean
  apiAvailable: boolean
}

const STYLE_JP: Record<string, string> = {
  NIGE: '逃げ',
  SENKO: '先行',
  SASHI: '差し',
  OIKOMI: '追込',
}

const SURFACE_JP: Record<string, string> = {
  turf: '芝',
  dirt: 'ダート',
  obstacle: '障害',
}

const BET_JP: Record<string, string> = {
  tansho: '単勝',
  fukusho: '複勝',
  umaren: '馬連',
  wide: 'ワイド',
  sanrenpuku: '3連複',
}

const ROLE_JP: Record<string, string> = {
  wide_osae: '抑えワイド',
  sanrenpuku_3rd_himo: '3連複ヒモ',
}

function getUpsetBadgeClass(label: string): string {
  if (label.includes('L2')) return 'badge-l2match'
  if (label.includes('上がり')) return 'badge-fast3f'
  return 'badge-upset'
}

function getPacePatternBadgeClass(code?: string): string {
  if (code === 'HIGH_PACE_ATTRITION') return 'badge-pace-high'
  if (code === 'SLOW_PACE_FRONT') return 'badge-pace-slow'
  return 'badge-pace-balanced'
}

function formatDateLabel(dateStr: string): string {
  const d = new Date(`${dateStr}T00:00:00+09:00`)
  const days = ['日', '月', '火', '水', '木', '金', '土']
  const w = Number.isNaN(d.getTime()) ? '' : `(${days[d.getDay()]})`
  return `${dateStr} ${w}`
}

function isWideMainBuy(r: RacePrediction): boolean {
  return r.wide_nagashi3_bet?.action === 'BUY'
}

function isBox5MainBuy(r: RacePrediction): boolean {
  return r.action === 'BUY' || r.baseline_bet?.action === 'BUY'
}

function isForm12Buy(r: RacePrediction): boolean {
  return r.sanrenpuku_form12_bet?.action === 'BUY'
}

function isAnyMainBuy(r: RacePrediction): boolean {
  return r.main_action === 'BUY' || isWideMainBuy(r) || isBox5MainBuy(r)
}

function getQuantWideTickets(r: RacePrediction): BetTicket[] {
  const opts = r.optimal_bets || []
  return opts.filter((t) => {
    if (t.bet_type !== 'wide') return false
    if (Array.isArray(t.source_strategies)) return t.source_strategies.includes('quant_wide')
    if (typeof t.is_quant_bet === 'boolean') return t.is_quant_bet
    return !t.is_upset_bet
  })
}

function resolveForm12Display(r: RacePrediction): {
  col1: number[]
  col2: number[]
  col3: number[]
  action: 'BUY' | 'SKIP'
  expectedValue: number
  hitProb: number
  evThreshold: number
  costYen: number
  skipReason?: string | null
  isFallback: boolean
} | null {
  const f12 = r.sanrenpuku_form12_bet
  if (f12 && f12.type === 'sanrenpuku_form_12' && f12.col1?.length) {
    return {
      col1: f12.col1,
      col2: f12.col2 || [],
      col3: f12.col3 || [],
      action: f12.action,
      expectedValue: f12.expected_value || 0,
      hitProb: f12.hit_prob || 0,
      evThreshold: f12.ev_threshold ?? 1.1,
      costYen: f12.cost_yen || 1200,
      skipReason: f12.skip_reason,
      isFallback: false,
    }
  }
  if (!r.horses || r.horses.length < 7 || r.surface === 'obstacle') return null
  const ranked = [...r.horses].sort(
    (a, b) => (b.l3_base_place_prob || 0) - (a.l3_base_place_prob || 0) || a.horse_num - b.horse_num,
  )
  const top7 = ranked.slice(0, 7).map((h) => h.horse_num)
  return {
    col1: [top7[0]],
    col2: top7.slice(1, 4),
    col3: top7.slice(1, 7),
    action: 'SKIP',
    expectedValue: 0,
    hitProb: 0,
    evThreshold: r.baseline_bet?.ev_threshold ?? 1.1,
    costYen: 1200,
    skipReason: '参考構成表示（次回予想生成からEV算出）',
    isFallback: true,
  }
}

function isWidePendingOdds(r: RacePrediction): boolean {
  if (r.is_locked_after_post) return false
  if (r.odds_status === 'PENDING_ODDS') return true
  const wn = r.wide_nagashi3_bet
  if (!wn) return false
  return Boolean(wn.skip_reason && wn.skip_reason.includes('オッズ未取得'))
}

function isBox5PendingOdds(r: RacePrediction): boolean {
  if (r.is_locked_after_post) return false
  if (r.odds_status === 'PENDING_ODDS') return true
  const sr = r.baseline_bet?.skip_reason || r.skip_reason || ''
  return sr.includes('オッズ未取得')
}

function isPendingOddsRace(r: RacePrediction): boolean {
  if (r.is_locked_after_post) return false
  return r.odds_status === 'PENDING_ODDS' || (isWidePendingOdds(r) && isBox5PendingOdds(r))
}

function formatMarkSymbol(m: HorseMarkEntry): string {
  if (m.markKey === 'renshita1') return '△1'
  if (m.markKey === 'renshita2') return '△2'
  return m.mark
}

function getSettlementItems(res?: RaceResultEntry | null): RaceBetSettlementItem[] {
  if (!res?.settlement) return []
  return [
    res.settlement.wide_nagashi3,
    res.settlement.sanrenpuku_box5,
    res.settlement.sanrenpuku_form12,
    res.settlement.quant_wide,
  ].filter(Boolean)
}

function hasAnyResultHit(res?: RaceResultEntry | null): boolean {
  if (!res?.is_finished) return false
  return getSettlementItems(res).some((s) => s.status === 'HIT')
}

function totalResultReturnYen(res?: RaceResultEntry | null): number {
  return getSettlementItems(res).reduce((sum, s) => sum + (s.status === 'HIT' ? s.return_yen || 0 : 0), 0)
}

export const RaceDashboard: React.FC<Props> = ({
  data,
  performance,
  backtest,
  raceResults,
  onRefreshOdds,
  refreshing,
  apiAvailable,
}) => {
  const dates = data?.available_dates?.length ? data.available_dates : data?.race_date ? [data.race_date] : []
  const [selectedDate, setSelectedDate] = useState<string>(dates[dates.length - 1] || '')
  const [selectedVenue, setSelectedVenue] = useState<string>('ALL')
  const [raceFilter, setRaceFilter] = useState<'ALL' | 'MAIN_BUY' | 'EV_WIDE' | 'ANY_CANDIDATE'>('ALL')
  const [selectedRaceId, setSelectedRaceId] = useState<string>('')

  const activeDate = dates.includes(selectedDate) ? selectedDate : dates[dates.length - 1] || ''

  const dateRaces = useMemo(() => {
    if (!data) return []
    return data.races.filter((r) => r.race_date === activeDate)
  }, [data, activeDate])

  const venues = useMemo(() => {
    const v = Array.from(new Set(dateRaces.map((r) => r.venue)))
    return v
  }, [dateRaces])

  const filteredRaces = useMemo(() => {
    return dateRaces.filter((r) => {
      if (selectedVenue !== 'ALL' && r.venue !== selectedVenue) return false
      const hasMain = isAnyMainBuy(r)
      const hasEvWide = getQuantWideTickets(r).length > 0
      if (raceFilter === 'MAIN_BUY' && !hasMain) return false
      if (raceFilter === 'EV_WIDE' && !hasEvWide) return false
      if (raceFilter === 'ANY_CANDIDATE' && !hasMain && !hasEvWide) return false
      return true
    })
  }, [dateRaces, selectedVenue, raceFilter])

  const selectedRace: RacePrediction | undefined = useMemo(() => {
    return filteredRaces.find((r) => r.race_id === selectedRaceId) || filteredRaces[0]
  }, [filteredRaces, selectedRaceId])

  const selectedRaceIndex = useMemo(() => {
    if (!selectedRace) return -1
    return filteredRaces.findIndex((r) => r.race_id === selectedRace.race_id)
  }, [filteredRaces, selectedRace])

  const raceMarks = useMemo(() => {
    if (!selectedRace) return null
    return computeRaceMarks(selectedRace)
  }, [selectedRace])

  const realizedMarkStats = useMemo(() => {
    const order: Array<{ key: string; symbol: string; label: string; className: string }> = [
      { key: 'honmei', symbol: '◎', label: '本命', className: 'mark-honmei' },
      { key: 'taikou', symbol: '○', label: '対抗', className: 'mark-taikou' },
      { key: 'tanana', symbol: '▲', label: '単穴', className: 'mark-tanana' },
      { key: 'renshita1', symbol: '△1', label: '連下1', className: 'mark-renshita' },
      { key: 'renshita2', symbol: '△2', label: '連下2', className: 'mark-renshita' },
      { key: 'ana', symbol: '☆', label: '展開逆転穴', className: 'mark-ana' },
    ]
    const daily =
      performance?.mark_daily_records?.length
        ? performance.mark_daily_records
        : backtest?.mark_daily_records?.length
          ? backtest.mark_daily_records
          : null

    if (daily) {
      const agg = new Map<string, { races: number; placeHits: number; winHits: number }>()
      for (const rec of daily) {
        const cur = agg.get(rec.mark) || { races: 0, placeHits: 0, winHits: 0 }
        cur.races += rec.races
        cur.placeHits += rec.place_hits
        cur.winHits += rec.win_hits
        agg.set(rec.mark, cur)
      }
      const totalBase = agg.get('honmei')?.races || 0
      const items = order
        .map((spec) => {
          const st = agg.get(spec.key)
          if (!st || st.races <= 0) return null
          return {
            ...spec,
            races: st.races,
            placeHits: st.placeHits,
            placeRate: (st.placeHits / st.races) * 100,
            winRate: (st.winHits / st.races) * 100,
          }
        })
        .filter((x): x is NonNullable<typeof x> => Boolean(x))
      return items.length > 0 ? { items, totalBase } : null
    }

    if (backtest?.mark_accuracy?.length) {
      const byKey = new Map(backtest.mark_accuracy.map((m) => [m.key, m]))
      const totalBase = byKey.get('honmei')?.races || 0
      const items = order
        .map((spec) => {
          const m = byKey.get(spec.key)
          if (!m || m.races <= 0) return null
          return {
            ...spec,
            races: m.races,
            placeHits: m.place_hits,
            placeRate: m.place_rate * 100,
            winRate: m.win_rate * 100,
          }
        })
        .filter((x): x is NonNullable<typeof x> => Boolean(x))
      return items.length > 0 ? { items, totalBase } : null
    }

    return null
  }, [performance, backtest])

  const wideBuyCount = dateRaces.filter(isWideMainBuy).length
  const box5BuyCount = dateRaces.filter(isBox5MainBuy).length
  const form12BuyCount = dateRaces.filter(isForm12Buy).length
  const anyBuyCount = dateRaces.filter(isAnyMainBuy).length
  const quantWideRaceCount = dateRaces.filter((r) => getQuantWideTickets(r).length > 0).length
  const anyCandidateCount = dateRaces.filter((r) => isAnyMainBuy(r) || getQuantWideTickets(r).length > 0).length
  const quantWideTotalYen = dateRaces.reduce(
    (acc, r) => acc + getQuantWideTickets(r).reduce((s, t) => s + (t.stake_yen || 0), 0),
    0,
  )
  const pendingOddsCount = dateRaces.filter(isPendingOddsRace).length
  const lockedCount = dateRaces.filter((r) => Boolean(r.is_locked_after_post)).length
  const win5Count = dateRaces.filter((r) => r.is_win5_leg).length
  const upsetBetTotal = dateRaces.reduce((acc, r) => acc + (r.upset_bets?.length || 0), 0)

  if (!data) {
    return (
      <div className="panel empty-state">
        <p>予想データ（predictions.json）がまだ生成されていません。</p>
        <p className="mono">jemi predict --date YYYY-MM-DD</p>
      </div>
    )
  }

  const probChartData = selectedRace
    ? [...selectedRace.horses]
        .sort((a, b) => b.l4_final_place_prob - a.l4_final_place_prob)
        .slice(0, 10)
        .map((h) => ({
          name: `${h.horse_num}番`,
          horseName: h.horse_name,
          L3基礎複勝: Number((h.l3_base_place_prob * 100).toFixed(1)),
          L4最終複勝: Number((h.l4_final_place_prob * 100).toFixed(1)),
          L4最終勝率: Number((h.l4_final_win_prob * 100).toFixed(1)),
        }))
    : []

  const wideEvThreshold = Number(data.ev_policy?.wide_nagashi3_ev_threshold ?? 1.2)
  const wideUnitYen = Number(data.ev_policy?.wide_nagashi3_unit_yen ?? 300)
  const box5EvThreshold = Number(data.ev_policy?.sanrenpuku_box5_ev_threshold ?? 1.1)

  return (
    <div>
      {/* 開催日・会場・BUYフィルタ・直前オッズ更新 */}
      <div className="controls-bar">
        <div className="pill-group" role="tablist" aria-label="開催日切替">
          {dates.map((d) => (
            <button
              key={d}
              id={`date-tab-${d}`}
              className={`pill-btn ${activeDate === d ? 'active' : ''}`}
              onClick={() => {
                setSelectedDate(d)
                setSelectedVenue('ALL')
                setSelectedRaceId('')
              }}
            >
              {formatDateLabel(d)}
            </button>
          ))}
        </div>

        <div className="pill-group" role="tablist" aria-label="会場切替">
          <button
            className={`pill-btn ${selectedVenue === 'ALL' ? 'active' : ''}`}
            onClick={() => setSelectedVenue('ALL')}
          >
            全会場 ({dateRaces.length}R)
          </button>
          {venues.map((v) => (
            <button
              key={v}
              id={`venue-tab-${v}`}
              className={`pill-btn ${selectedVenue === v ? 'active' : ''}`}
              onClick={() => setSelectedVenue(v)}
            >
              {v}
            </button>
          ))}
        </div>

        <div className="pill-group" role="tablist" aria-label="買い目フィルタ">
          <button
            type="button"
            className={`pill-btn ${raceFilter === 'ALL' ? 'active' : ''}`}
            onClick={() => setRaceFilter('ALL')}
          >
            全レース ({dateRaces.length})
          </button>
          <button
            id="toggle-buy-only"
            type="button"
            className={`pill-btn ${raceFilter === 'MAIN_BUY' ? 'active' : ''}`}
            onClick={() => setRaceFilter((f) => (f === 'MAIN_BUY' ? 'ALL' : 'MAIN_BUY'))}
          >
            <Filter size={12} style={{ marginRight: 3, verticalAlign: 'middle' }} />
            メインBUY ({anyBuyCount}R)
          </button>
          <button
            id="toggle-ev-wide"
            type="button"
            className={`pill-btn ${raceFilter === 'EV_WIDE' ? 'active' : ''}`}
            onClick={() => setRaceFilter((f) => (f === 'EV_WIDE' ? 'ALL' : 'EV_WIDE'))}
          >
            EV厳選ワイド ({quantWideRaceCount}R)
          </button>
          <button
            id="toggle-any-candidate"
            type="button"
            className={`pill-btn ${raceFilter === 'ANY_CANDIDATE' ? 'active' : ''}`}
            onClick={() => setRaceFilter((f) => (f === 'ANY_CANDIDATE' ? 'ALL' : 'ANY_CANDIDATE'))}
          >
            メイン+EV ({anyCandidateCount}R)
          </button>
          {apiAvailable && (
            <button
              id="btn-refresh-odds"
              className="action-btn primary"
              disabled={refreshing}
              onClick={onRefreshOdds}
            >
              <RefreshCw size={14} />
              {refreshing ? 'オッズ更新中...' : '発走前オッズ最新化'}
            </button>
          )}
        </div>
      </div>

      {/* サマリーKPI（標準メイン2本立て ＋ 通常定量EV厳選ワイド） */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">開催日 / 購入対象サマリー</div>
          <div className="kpi-value mono" style={{ fontSize: 16 }}>
            メインBUY {anyBuyCount}R{' '}
            <span style={{ color: 'hsl(206, 72%, 34%)' }}>/ EV厳選 {quantWideRaceCount}Rあり</span>
          </div>
          <div className="kpi-sub">
            {activeDate}（全{dateRaces.length}R・メイン計 {(wideBuyCount * wideUnitYen * 3 + box5BuyCount * 1000).toLocaleString()}円 / EV厳選W {quantWideTotalYen.toLocaleString()}円）
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">メイン① ワイド◎軸流し3点</div>
          <div className="kpi-value mono positive">{wideBuyCount} R BUY</div>
          <div className="kpi-sub">
            {wideUnitYen}円×3点＝{(wideUnitYen * 3).toLocaleString()}円（EV≧{wideEvThreshold.toFixed(2)}）
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">メイン② 3連複（BOX5 / 新7頭12点F）</div>
          <div className="kpi-value mono positive" style={{ fontSize: 17 }}>
            BOX5 {box5BuyCount}R <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>/ 12点F {form12BuyCount}R</span>
          </div>
          <div className="kpi-sub">
            5頭BOX 1,000円 / 7頭12点F 1,200円（EV≧{box5EvThreshold.toFixed(2)}）
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">★通常定量EV厳選（ワイド）/ 更新</div>
          <div className="kpi-value mono" style={{ fontSize: 16, color: quantWideRaceCount > 0 ? 'hsl(206, 72%, 34%)' : undefined }}>
            EV厳選 {quantWideRaceCount}R ({quantWideTotalYen.toLocaleString()}円)
          </div>
          <div className="kpi-sub">
            WIN5 {win5Count}R / 穴 {upsetBetTotal}点 / {new Date(data.odds_updated_at || data.generated_at).toLocaleString('ja-JP')}
          </div>
        </div>
      </div>

      {/* オッズ未取得・前売り段階の分かりやすい案内バナー */}
      {pendingOddsCount > 0 && (
        <div className="pending-odds-banner" role="status">
          <Clock size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>
              実オッズ未取得／発売待ちのレースが {pendingOddsCount} / {dateRaces.length} R あります
            </strong>
            <div>
              前売り開始前などでワイド・3連複の実オッズが未反映のため、EVは暫定未計算（オッズ待ち）表示になっています。
              前日 21:00・開催当日 08:30 / 11:00 / 12:30 / 13:20 / 14:05（JST）に自動で最新オッズを取得し、BUY/SKIP判定へ切り替わります。
            </div>
          </div>
        </div>
      )}

      {lockedCount > 0 && pendingOddsCount === 0 && (
        <div className="locked-post-banner" role="status">
          <Lock size={15} style={{ flexShrink: 0 }} />
          <span>
            発走済み／確定済みレース {lockedCount} R は発走前時点の予想・オッズ・BUY判定で凍結ロックされています（レース後の後出し上書き禁止）。
          </span>
        </div>
      )}

      {/* スマホ専用：画面上部Stickyレース選択ナビ（ドロップダウン＋前へ/次へ＋横スクロールタブ） */}
      {filteredRaces.length > 0 && (
        <div className="mobile-race-switcher" aria-label="モバイル用レース切替">
          <div className="mobile-race-nav-row">
            <button
              id="mobile-race-prev"
              type="button"
              className="mobile-race-arrow"
              aria-label="前のレース"
              disabled={selectedRaceIndex <= 0}
              onClick={() => {
                if (selectedRaceIndex > 0) setSelectedRaceId(filteredRaces[selectedRaceIndex - 1].race_id)
              }}
            >
              <ChevronLeft size={17} />
            </button>

            <select
              id="mobile-race-select"
              className="mobile-race-select"
              aria-label="レースを選択"
              value={selectedRace?.race_id || ''}
              onChange={(e) => setSelectedRaceId(e.target.value)}
            >
              {filteredRaces.map((r) => {
                const tags = [isWideMainBuy(r) ? 'ワイド' : '', isBox5MainBuy(r) ? 'BOX5' : ''].filter(Boolean)
                const evWideCount = getQuantWideTickets(r).length
                const pending = isPendingOddsRace(r)
                const tagStr =
                  tags.length > 0
                    ? `BUY:${tags.join('+')}${evWideCount > 0 ? '+EV厳選' : ''}`
                    : evWideCount > 0
                      ? `EV厳選(${evWideCount}点)`
                      : pending
                        ? 'オッズ待ち'
                        : r.is_locked_after_post
                          ? '発走済'
                          : 'SKIP'
                return (
                  <option key={r.race_id} value={r.race_id}>
                    {r.venue}
                    {r.race_no}R {r.race_name} [{tagStr} / Rank {r.rank}]
                  </option>
                )
              })}
            </select>

            <button
              id="mobile-race-next"
              type="button"
              className="mobile-race-arrow"
              aria-label="次のレース"
              disabled={selectedRaceIndex < 0 || selectedRaceIndex >= filteredRaces.length - 1}
              onClick={() => {
                if (selectedRaceIndex >= 0 && selectedRaceIndex < filteredRaces.length - 1) {
                  setSelectedRaceId(filteredRaces[selectedRaceIndex + 1].race_id)
                }
              }}
            >
              <ChevronRight size={17} />
            </button>
          </div>

          <div className="mobile-race-chips" role="tablist" aria-label="レース一覧タブ">
            {filteredRaces.map((r) => {
              const isAct = selectedRace?.race_id === r.race_id
              const wBuy = isWideMainBuy(r)
              const bBuy = isBox5MainBuy(r)
              const hasEvWide = getQuantWideTickets(r).length > 0
              const pending = isPendingOddsRace(r)
              return (
                <button
                  key={r.race_id}
                  type="button"
                  role="tab"
                  aria-selected={isAct}
                  className={`mobile-race-chip ${isAct ? 'active' : ''}`}
                  onClick={() => setSelectedRaceId(r.race_id)}
                >
                  <span className="mono">
                    {r.venue}
                    {r.race_no}R
                  </span>
                  {wBuy && <span className="mobile-chip-buy">ワ</span>}
                  {bBuy && <span className="mobile-chip-buy">3連</span>}
                  {hasEvWide && <span className="mobile-chip-ev">EV</span>}
                  {!wBuy && !bBuy && !hasEvWide && pending && <span className="mobile-chip-buy">待</span>}
                </button>
              )
            })}
          </div>
        </div>
      )}

      {/* メイン2カラム：左レース一覧（PC表示） / 右レース詳細 */}
      <div className="race-layout">
        <aside className="race-list race-list-desktop" aria-label="レース一覧">
          {filteredRaces.length === 0 ? (
            <div className="panel empty-state">条件に一致するレースがありません。</div>
          ) : (
            filteredRaces.map((r) => {
              const wBuy = isWideMainBuy(r)
              const bBuy = isBox5MainBuy(r)
              const evWideTix = getQuantWideTickets(r)
              const hasEvWide = evWideTix.length > 0
              const maxEvWide = hasEvWide ? Math.max(...evWideTix.map((t) => t.ev || 0)) : 0
              const pending = isPendingOddsRace(r)
              const wn3 = r.wide_nagashi3_bet
              const rResult = raceResults?.results?.[r.race_id]
              const isResultHit = hasAnyResultHit(rResult)
              return (
                <button
                  key={r.race_id}
                  id={`race-card-${r.race_id}`}
                  className={`race-card ${selectedRace?.race_id === r.race_id ? 'selected' : ''}`}
                  onClick={() => setSelectedRaceId(r.race_id)}
                >
                  <div className="race-card-top">
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                      <span className="mono" style={{ fontWeight: 700, fontSize: 13 }}>
                        {r.venue} {r.race_no}R
                      </span>
                      {r.start_time && (
                        <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                          {r.start_time}
                        </span>
                      )}
                      {r.is_win5_leg && <span className="badge badge-win5">WIN5</span>}
                      {r.is_locked_after_post && (
                        <span className="badge badge-locked" title={r.locked_reason || '発走済みロック'}>
                          <Lock size={10} /> 発走済
                        </span>
                      )}
                      {(r.upset_candidates?.length || 0) > 0 && (
                        <span className="badge badge-upset">穴{r.upset_candidates?.length}</span>
                      )}
                    </div>
                    <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
                      {isResultHit && <span className="badge badge-result-hit">的中</span>}
                      <span className={`badge badge-rank-${r.rank}`}>Rank {r.rank}</span>
                      {wBuy && <span className="badge badge-wide-buy">ワイドBUY</span>}
                      {bBuy && <span className="badge badge-box5-buy">BOX5 BUY</span>}
                      {hasEvWide && <span className="badge badge-quant-wide">EV厳選あり</span>}
                      {!wBuy && !bBuy && !hasEvWide && pending && <span className="badge badge-pending-odds">オッズ待ち</span>}
                      {!wBuy && !bBuy && !hasEvWide && !pending && <span className="badge badge-skip">SKIP</span>}
                    </div>
                  </div>
                  <div className="race-title">{r.race_name}</div>
                  <div className="race-meta" style={{ marginBottom: 6 }}>
                    <span>
                      {SURFACE_JP[r.surface] || r.surface} {r.distance}m
                    </span>
                    <span>{r.grade_class}</span>
                    <span>{r.field_size}頭</span>
                  </div>
                  <div className="race-meta mono" style={{ marginBottom: 6, fontSize: 11, flexWrap: 'wrap' }}>
                    {pending && !hasEvWide ? (
                      <span style={{ color: 'hsl(206, 72%, 32%)', fontWeight: 600 }}>
                        実オッズ未取得／当日更新待ち（EV未計算）
                      </span>
                    ) : (
                      <>
                        <span>
                          ①ワイドEV <strong className={wBuy ? 'ev-high' : ''}>{(wn3?.expected_value ?? 0).toFixed(2)}</strong>
                        </span>
                        <span>
                          ②BOX5 EV <strong className={bBuy ? 'ev-high' : ''}>{r.baseline_bet.expected_value.toFixed(2)}</strong>
                        </span>
                        {hasEvWide && (
                          <span style={{ color: 'hsl(206, 72%, 32%)', fontWeight: 700 }}>
                            EV厳選W {evWideTix.length}点(最大{maxEvWide.toFixed(2)})
                          </span>
                        )}
                      </>
                    )}
                  </div>
                  <div className="box-strip">
                    {wn3?.axis_horse_num != null && (
                      <>
                        <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>◎軸:</span>
                        <span className="box-num box-num-axis">{wn3.axis_horse_num}</span>
                      </>
                    )}
                    <span style={{ fontSize: 11, color: 'var(--text-secondary)', marginLeft: 4 }}>BOX5:</span>
                    {r.box_numbers.map((n) => (
                      <span key={n} className="box-num">
                        {n}
                      </span>
                    ))}
                  </div>
                </button>
              )
            })
          )}
        </aside>

        {/* 右ペイン：選択レース詳細 */}
        {selectedRace && (
          <div>
            {/* レースヘッダ＆標準メイン2本立て買い目 */}
            <section className="panel">
              <div className="panel-header">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 4 }}>
                    {isWideMainBuy(selectedRace) && <span className="badge badge-wide-buy">メイン① ワイドBUY</span>}
                    {isBox5MainBuy(selectedRace) && <span className="badge badge-box5-buy">メイン② BOX5 BUY</span>}
                    {!isAnyMainBuy(selectedRace) && isPendingOddsRace(selectedRace) && (
                      <span className="badge badge-pending-odds">オッズ未取得・更新待ち</span>
                    )}
                    {!isAnyMainBuy(selectedRace) && !isPendingOddsRace(selectedRace) && (
                      <span className="badge badge-skip">2本立て SKIP</span>
                    )}
                    {selectedRace.is_locked_after_post && (
                      <span className="badge badge-locked" title={selectedRace.locked_reason || '発走済みロック'}>
                        <Lock size={11} /> 発走済ロック
                      </span>
                    )}
                    <span className={`badge badge-rank-${selectedRace.rank}`}>Rank {selectedRace.rank}</span>
                    <span className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                      信頼度 {selectedRace.confidence.toFixed(1)} / 100
                    </span>
                    {selectedRace.is_win5_leg && <span className="badge badge-win5">WIN5 対象</span>}
                  </div>
                  <h2 className="panel-title">
                    {selectedRace.venue} {selectedRace.race_no}R {selectedRace.race_name}
                  </h2>
                  <div className="section-sub">
                    {selectedRace.race_date} {selectedRace.start_time} 発走 /{' '}
                    {SURFACE_JP[selectedRace.surface] || selectedRace.surface} {selectedRace.distance}m /{' '}
                    {selectedRace.grade_class} / 馬場: {selectedRace.track_condition || '-'} / {selectedRace.field_size}頭
                  </div>
                </div>
                <div className="mono" style={{ textAlign: 'right', fontSize: 12 }}>
                  <div style={{ color: 'var(--text-secondary)', fontSize: 11 }}>このレースのメイン投資予定</div>
                  <div style={{ fontSize: 18, fontWeight: 800, color: isAnyMainBuy(selectedRace) ? 'var(--accent-turf)' : 'var(--text-secondary)' }}>
                    {(
                      (isWideMainBuy(selectedRace) ? selectedRace.wide_nagashi3_bet?.cost_yen ?? wideUnitYen * 3 : 0) +
                      (isBox5MainBuy(selectedRace) ? selectedRace.baseline_bet.cost_yen : 0)
                    ).toLocaleString()} 円
                  </div>
                </div>
              </div>

              {selectedRace.is_locked_after_post && (
                <div className="locked-post-banner">
                  <Lock size={14} style={{ flexShrink: 0 }} />
                  <span>
                    {selectedRace.locked_reason || '発走時刻経過済みのため予想ロック'}（発走後の確定オッズによる後出しBUY・上書きを防止しています）
                  </span>
                </div>
              )}

              {/* 実戦主力ポートフォリオ＆標準補助枠（S-2再編） */}
              <div className="dual-main-section" aria-label="実戦主力ポートフォリオと標準補助枠">
                {/* 上段：実戦主力ポートフォリオ（buy_sokupat_jemi3.py デフォルト購入対象） */}
                <div className="dual-main-heading">
                  <span>★ 実戦主力ポートフォリオ（buy_sokupat_jemi3.py 推奨デフォルト：--buy-mode primary）</span>
                  <span className="section-sub">①EV厳選ワイド（回収率重視）＋ ②3連複7頭12点F（ヒモ荒れ捕捉）</span>
                </div>

                <div className="dual-main-grid" style={{ marginBottom: 12 }}>
                  {/* 主力①：★通常定量EV厳選（ワイド） */}
                  {(() => {
                    const evWideTix = getQuantWideTickets(selectedRace)
                    const hasEvWide = evWideTix.length > 0
                    const totalEvYen = evWideTix.reduce((s, t) => s + (t.stake_yen || 0), 0)
                    const evPending = !hasEvWide && isWidePendingOdds(selectedRace)
                    const evThr = Number(data.ev_policy?.wide_ev_threshold ?? 1.2)
                    const horseNameByNum = new Map(selectedRace.horses.map((h) => [h.horse_num, h.horse_name]))
                    const formatPairNames = (combo: string) =>
                      combo
                        .split('-')
                        .map((p) => {
                          const n = Number(p)
                          const nm = horseNameByNum.get(n)
                          return nm ? `${n}${nm}` : p
                        })
                        .join(' - ')
                    return (
                      <div
                        className={`main-pillar-card ${hasEvWide ? 'is-buy' : evPending ? 'is-pending' : ''}`}
                        title="上位7頭プール21通りから死に票を除き、Conservative EV>=1.20のワイドのみ厳選"
                      >
                        <div className="main-pillar-top">
                          <div className="main-pillar-title">
                            <span>① ★ 通常定量EV厳選（ワイド）</span>
                            {hasEvWide && (
                              <span className="mono" style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-secondary)' }}>
                                {evWideTix.length}点・計{totalEvYen.toLocaleString()}円
                              </span>
                            )}
                          </div>
                          <span
                            className={`badge ${hasEvWide ? 'badge-quant-wide' : evPending ? 'badge-pending-odds' : 'badge-skip'}`}
                          >
                            {hasEvWide ? '主力BUY' : evPending ? 'オッズ待ち' : 'SKIP'}
                          </span>
                        </div>
                        <div className="section-sub" style={{ marginBottom: 4 }}>
                          5,000回MC同時確率 × オッズ（EV≧{evThr.toFixed(2)}厳選・死に票ゼロ）
                        </div>
                        {hasEvWide ? (
                          <div className="wide-ticket-chips mono">
                            {evWideTix.map((t) => (
                              <span key={`qw-${t.combination}`} className="wide-ticket-chip ev-wide-chip">
                                <strong>{t.combination}</strong>
                                <span style={{ fontFamily: 'inherit', color: 'var(--text-secondary)' }}>
                                  ({formatPairNames(t.combination)})
                                </span>
                                <span>{t.odds.toFixed(1)}倍</span>
                                <span>{(t.stake_yen || 0).toLocaleString()}円</span>
                                <span>的中{(t.prob * 100).toFixed(1)}%</span>
                                <span className="ev-high">EV {t.ev.toFixed(2)}</span>
                              </span>
                            ))}
                          </div>
                        ) : (
                          <div className="section-sub">
                            {evPending
                              ? 'ワイドオッズ未発売／当日オッズ更新待ち'
                              : `基準EV≧${evThr.toFixed(2)}を満たす厳選ワイドペアなし`}
                          </div>
                        )}
                      </div>
                    )
                  })()}

                  {/* 主力②：3連複 7頭12点フォーメーション */}
                  {(() => {
                    const f12 = resolveForm12Display(selectedRace)
                    const fBuy = Boolean(f12 && !f12.isFallback && f12.action === 'BUY')
                    const fPending = !fBuy && isBox5PendingOdds(selectedRace)
                    return (
                      <div
                        className={`main-pillar-card is-box5 ${fBuy ? 'is-buy' : fPending ? 'is-pending' : ''}`}
                        title="1頭目＝1位(◎) / 2頭目＝2〜4位 / 3頭目＝2〜7位の計12点フォーメーション（EV>=1.15）"
                      >
                        <div className="main-pillar-top">
                          <div className="main-pillar-title">
                            <span>② 3連複 7頭12点F</span>
                            <span className="mono" style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-secondary)' }}>
                              100円×12点＝{(f12?.costYen ?? 1200).toLocaleString()}円
                            </span>
                          </div>
                          <span className={`badge ${fBuy ? 'badge-buy' : fPending ? 'badge-pending-odds' : 'badge-skip'}`}>
                            {f12?.isFallback ? '参考表示' : fBuy ? '主力BUY' : fPending ? 'オッズ待ち' : 'SKIP'}
                          </span>
                        </div>
                        <div className="section-sub" style={{ marginBottom: 4 }}>
                          L3基礎複勝上位7頭（1頭目◎ / 2頭目2〜4位 / 3頭目2〜7位）× L4 MC EV判定
                        </div>
                        {f12 ? (
                          <>
                            <div className="form12-cols mono" style={{ marginBottom: 4 }}>
                              <span>
                                1頭目(◎): <strong>{f12.col1.join(',')}</strong>
                              </span>
                              <span>
                                2頭目(2〜4位): <strong>{f12.col2.join(',')}</strong>
                              </span>
                              <span>
                                3頭目(2〜7位): <strong>{f12.col3.join(',')}</strong>
                              </span>
                            </div>
                            {!f12.isFallback ? (
                              <div className="main-pillar-metrics mono">
                                {fPending ? (
                                  <span style={{ color: 'hsl(206, 72%, 32%)', fontWeight: 700 }}>
                                    12点EV: 未計算（3連複オッズ待ち）
                                  </span>
                                ) : (
                                  <span>
                                    12点EV:{' '}
                                    <strong className={f12.expectedValue >= f12.evThreshold ? 'ev-high' : ''}>
                                      {f12.expectedValue.toFixed(2)}
                                    </strong>{' '}
                                    (基準≧{f12.evThreshold.toFixed(2)})
                                  </span>
                                )}
                                <span>MC的中率 {(f12.hitProb * 100).toFixed(1)}%</span>
                              </div>
                            ) : (
                              <div className="section-sub">{f12.skipReason}</div>
                            )}
                            {!fBuy && !f12.isFallback && f12.skipReason && (
                              <div className="section-sub">
                                {fPending ? '状態：' : '見送り理由：'}
                                {f12.skipReason}
                              </div>
                            )}
                          </>
                        ) : (
                          <div className="section-sub">出走頭数不足または障害戦のため対象外</div>
                        )}
                      </div>
                    )
                  })()}
                </div>

                {/* 下段：標準補助枠（死に票カット・L4 MC統一） */}
                <div className="dual-main-heading" style={{ marginTop: 4 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>
                    標準補助枠（--buy-mode main_only / both で選択可）
                  </span>
                  <span className="section-sub">補助① ワイド◎軸流し（死に票カット・EV傾斜）＋ 補助② 3連複BOX5（L4 MC選出）</span>
                </div>

                <div className="dual-main-grid">
                  {/* 補助①：ワイド ◎軸流し（死に票カット1〜3点可変・ハーフケリー配分） */}
                  {(() => {
                    const wn3 = selectedRace.wide_nagashi3_bet
                    const wBuy = isWideMainBuy(selectedRace)
                    const wPending = !wBuy && isWidePendingOdds(selectedRace)
                    const wPoints = wn3?.tickets?.length || wn3?.points || 0
                    const wCost = wn3?.cost_yen ?? 0
                    const wGuarded = Boolean(wn3?.torigami_guarded)
                    return (
                      <div
                        className={`main-pillar-card ${wBuy ? 'is-buy' : wPending ? 'is-pending' : ''}`}
                        title="L3基礎複勝上位4頭（◎→○▲△）から死に票（個別EV<1.10）を除外し、上限付きハーフケリー傾斜配分"
                      >
                        <div className="main-pillar-top">
                          <div className="main-pillar-title">
                            <span>補助① ワイド ◎軸流し{wPoints > 0 ? `（${wPoints}点）` : ''}</span>
                            {wCost > 0 && (
                              <span className="mono" style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-secondary)' }}>
                                計{wCost.toLocaleString()}円
                              </span>
                            )}
                            {wGuarded && <span className="badge badge-fast3f">死に票カット/EV傾斜</span>}
                          </div>
                          <span className={`badge ${wBuy ? 'badge-buy' : wPending ? 'badge-pending-odds' : 'badge-skip'}`}>
                            {wBuy ? 'BUY' : wPending ? 'オッズ待ち' : 'SKIP'}
                          </span>
                        </div>
                        <div className="section-sub" style={{ marginBottom: 4 }}>
                          個別票EV≧1.10のみ採用（1〜3点可変）・上限付きハーフケリー傾斜配分
                        </div>

                        {wn3 && wn3.axis_horse_num != null ? (
                          <>
                            <div className="box-strip">
                              <span style={{ fontSize: 11, fontWeight: 700, color: '#dc2626' }}>◎軸</span>
                              <span className="box-num box-num-axis">{wn3.axis_horse_num}</span>
                              <span style={{ fontSize: 12, fontWeight: 700 }}>{wn3.axis_horse_name || ''}</span>
                              <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>→</span>
                              {wn3.partner_horse_nums.map((pn) => (
                                <span key={pn} className="box-num">
                                  {pn}
                                </span>
                              ))}
                            </div>

                            <div className="main-pillar-metrics mono">
                              {wPending ? (
                                <span style={{ color: 'hsl(206, 72%, 32%)', fontWeight: 700 }}>
                                  EV: 未計算（ワイドオッズ待ち）
                                </span>
                              ) : (
                                <span>
                                  EV:{' '}
                                  <strong className={wn3.expected_value >= (wn3.ev_threshold ?? wideEvThreshold) ? 'ev-high' : ''}>
                                    {wn3.expected_value.toFixed(2)}
                                  </strong>{' '}
                                  (基準≧{(wn3.ev_threshold ?? wideEvThreshold).toFixed(2)})
                                </span>
                              )}
                              <span>MC的中率 {(wn3.hit_prob * 100).toFixed(1)}%</span>
                            </div>

                            {wn3.tickets && wn3.tickets.length > 0 && (
                              <div className="wide-ticket-chips mono">
                                {wn3.tickets.map((t) => (
                                  <span key={t.combination} className="wide-ticket-chip">
                                    <strong>{t.combination}</strong>
                                    <span>{t.odds > 0 ? `${t.odds.toFixed(1)}倍` : 'オッズ待ち'}</span>
                                    <span>{(t.stake_yen || wideUnitYen).toLocaleString()}円</span>
                                    <span className={t.ev >= 1.2 ? 'ev-high' : ''}>
                                      {t.odds > 0 ? `EV ${t.ev.toFixed(2)}` : 'EV -'}
                                    </span>
                                  </span>
                                ))}
                              </div>
                            )}

                            {!wBuy && wn3.skip_reason && (
                              <div className="section-sub">
                                {wPending ? '状態：' : '見送り理由：'}
                                {wn3.skip_reason}
                              </div>
                            )}
                          </>
                        ) : (
                          <div className="section-sub">ワイド◎軸流しデータなし</div>
                        )}
                      </div>
                    )
                  })()}

                  {/* 補助②：3連複 5頭BOX（L4 MC選出へ統一・1,000円） */}
                  {(() => {
                    const bBuy = isBox5MainBuy(selectedRace)
                    const bPending = !bBuy && isBox5PendingOdds(selectedRace)
                    const bThr = selectedRace.baseline_bet.ev_threshold ?? box5EvThreshold
                    return (
                      <div
                        className={`main-pillar-card is-box5 ${bBuy ? 'is-buy' : bPending ? 'is-pending' : ''}`}
                        title="L4 MC最終複勝上位5頭を選定し、L4 MC同時的中確率×実オッズでEV判定（L3選出から統一）"
                      >
                        <div className="main-pillar-top">
                          <div className="main-pillar-title">
                            <span>補助② 3連複 5頭BOX（L4 MC）</span>
                            <span className="mono" style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-secondary)' }}>
                              100円×10点＝{selectedRace.baseline_bet.cost_yen.toLocaleString()}円
                            </span>
                          </div>
                          <span className={`badge ${bBuy ? 'badge-buy' : bPending ? 'badge-pending-odds' : 'badge-skip'}`}>
                            {bBuy ? 'BUY' : bPending ? 'オッズ待ち' : 'SKIP'}
                          </span>
                        </div>
                        <div className="section-sub" style={{ marginBottom: 4 }}>
                          L4 MC最終複勝上位5頭 × L4 MC（{(selectedRace.simulation_summary?.n_trials ?? 5000).toLocaleString()}回）EV判定
                        </div>

                        <div className="box-strip">
                          <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>BOX5:</span>
                          {selectedRace.box_numbers.map((n) => (
                            <span key={n} className="box-num">
                              {n}
                            </span>
                          ))}
                        </div>

                        <div className="main-pillar-metrics mono">
                          {bPending ? (
                            <span style={{ color: 'hsl(206, 72%, 32%)', fontWeight: 700 }}>
                              10点EV: 未計算（3連複オッズ待ち）
                            </span>
                          ) : (
                            <span>
                              10点EV:{' '}
                              <strong className={selectedRace.baseline_bet.expected_value >= bThr ? 'ev-high' : ''}>
                                {selectedRace.baseline_bet.expected_value.toFixed(2)}
                              </strong>{' '}
                              (基準≧{bThr.toFixed(2)})
                            </span>
                          )}
                          <span>MC的中率 {(selectedRace.baseline_bet.hit_prob * 100).toFixed(1)}%</span>
                        </div>

                        {!bBuy && (selectedRace.baseline_bet.skip_reason || selectedRace.skip_reason) && (
                          <div className="section-sub">
                            {bPending ? '状態：' : '見送り理由：'}
                            {selectedRace.baseline_bet.skip_reason || selectedRace.skip_reason}
                          </div>
                        )}
                      </div>
                    )
                  })()}
                </div>
              </div>

              {/* レース結果・的中判定パネル（確定済みレース：予想データとは分離された race_results.json から紐付け） */}
              {(() => {
                const selectedResult = raceResults?.results?.[selectedRace.race_id]
                if (!selectedResult) {
                  return (
                    <div className="result-pending-strip" aria-label="レース結果未確定">
                      <Clock size={12} />
                      <span>結果未確定（レース確定・結果収集後に着順・払戻・的中判定を表示します）</span>
                    </div>
                  )
                }

                if (selectedResult.race_status === 'CANCELED') {
                  return (
                    <div className="race-result-panel is-canceled" aria-label="開催中止">
                      <div className="race-result-header" style={{ marginBottom: 0 }}>
                        <div className="race-result-title">
                          <span>レース結果・的中判定</span>
                          <span className="badge badge-result-refund">開催中止</span>
                        </div>
                        <span className="section-sub">開催中止のため購入チケットは返還対象です。</span>
                      </div>
                    </div>
                  )
                }

                if (!selectedResult.is_finished) {
                  return (
                    <div className="result-pending-strip" aria-label="レース結果未確定">
                      <Clock size={12} />
                      <span>結果未確定（レース確定・結果収集後に着順・払戻・的中判定を表示します）</span>
                    </div>
                  )
                }

                const anyHit = hasAnyResultHit(selectedResult)
                const totalReturn = totalResultReturnYen(selectedResult)
                const scratched = selectedResult.scratched_horse_nums || []
                const settlementRows: Array<{ key: string; label: string; item: RaceBetSettlementItem }> = [
                  {
                    key: 'wide_nagashi3',
                    label: 'メイン① ワイド◎軸流し3点',
                    item: selectedResult.settlement.wide_nagashi3,
                  },
                  {
                    key: 'sanrenpuku_box5',
                    label: 'メイン② 3連複5頭BOX',
                    item: selectedResult.settlement.sanrenpuku_box5,
                  },
                  {
                    key: 'sanrenpuku_form12',
                    label: '新方式 3連複7頭12点F',
                    item: selectedResult.settlement.sanrenpuku_form12,
                  },
                  {
                    key: 'quant_wide',
                    label: '★通常定量EV厳選（ワイド）',
                    item: selectedResult.settlement.quant_wide,
                  },
                ]
                const payoutGroups: Array<{
                  key: 'tansho' | 'fukusho' | 'wide' | 'sanrenpuku'
                  label: string
                }> = [
                  { key: 'tansho', label: '単勝' },
                  { key: 'fukusho', label: '複勝' },
                  { key: 'wide', label: 'ワイド' },
                  { key: 'sanrenpuku', label: '3連複' },
                ]

                return (
                  <div
                    className={`race-result-panel ${anyHit ? 'has-hit' : ''}`}
                    aria-label="レース結果・的中判定"
                  >
                    <div className="race-result-header">
                      <div className="race-result-title">
                        <span>レース結果・的中判定</span>
                        <span className="badge badge-result-finished">確定</span>
                        {anyHit && (
                          <span className="badge badge-result-hit-gold mono">
                            的中 払戻 {totalReturn.toLocaleString()}円
                          </span>
                        )}
                      </div>
                      {scratched.length > 0 && (
                        <span className="badge badge-result-refund mono">
                          取消/除外: {scratched.join(', ')}番
                        </span>
                      )}
                    </div>

                    {/* 1. 確定着順（1着〜3着・同着対応） */}
                    <div className="race-result-section-label">確定着順（1着〜3着・予想印照合）</div>
                    {selectedResult.top3 && selectedResult.top3.length > 0 ? (
                      <div className="result-top3-wrap">
                        <table className="result-top3-table">
                          <thead>
                            <tr>
                              <th>着順</th>
                              <th>予想印</th>
                              <th>馬番</th>
                              <th>馬名</th>
                              <th>人気・単勝オッズ</th>
                              <th>着差</th>
                            </tr>
                          </thead>
                          <tbody>
                            {selectedResult.top3.map((row) => {
                              const mk = raceMarks?.byHorseNum.get(row.horse_num)
                              const posClass =
                                row.finish_pos === 1
                                  ? 'pos-badge-1'
                                  : row.finish_pos === 2
                                    ? 'pos-badge-2'
                                    : 'pos-badge-3'
                              return (
                                <tr key={`${row.finish_pos}-${row.horse_num}`}>
                                  <td>
                                    <span className={`pos-badge ${posClass} mono`}>{row.finish_pos}着</span>
                                  </td>
                                  <td>
                                    {mk ? (
                                      <span className={`mark-badge ${mk.className}`} title={mk.label}>
                                        {formatMarkSymbol(mk)}
                                      </span>
                                    ) : (
                                      <span style={{ color: 'var(--text-secondary)' }}>－</span>
                                    )}
                                  </td>
                                  <td>
                                    <span className={`waku-badge waku-${row.frame_num || 'default'}`}>
                                      {row.horse_num}
                                    </span>
                                  </td>
                                  <td style={{ fontWeight: 700 }}>{row.horse_name}</td>
                                  <td className="mono">
                                    {row.popularity != null ? `${row.popularity}人気` : '-'}
                                    {row.win_odds != null ? ` / ${row.win_odds.toFixed(1)}倍` : ''}
                                  </td>
                                  <td className="mono">{row.margin || (row.finish_pos === 1 ? '-' : '')}</td>
                                </tr>
                              )
                            })}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <div className="section-sub">確定着順データが未登録です。</div>
                    )}

                    {/* 2. JRA公式払戻金 */}
                    <div className="race-result-section-label">JRA公式払戻金（100円あたり）</div>
                    <div className="result-payouts-grid">
                      {payoutGroups.map((pg) => {
                        const items = selectedResult.payouts?.[pg.key] || []
                        return (
                          <div key={pg.key} className="result-payout-box">
                            <div className="result-payout-type">{pg.label}</div>
                            {items.length > 0 ? (
                              items.map((it, idx) => (
                                <div key={`${pg.key}-${it.combination}-${idx}`} className="result-payout-row mono">
                                  <span className="result-payout-combo">{it.combination}</span>
                                  <span style={{ display: 'flex', alignItems: 'baseline', gap: 4 }}>
                                    <span className="result-payout-yen">{it.payout_yen.toLocaleString()}円</span>
                                    {it.popularity != null && (
                                      <span className="result-payout-pop">({it.popularity}人気)</span>
                                    )}
                                  </span>
                                </div>
                              ))
                            ) : (
                              <span className="section-sub">データなし</span>
                            )}
                          </div>
                        )
                      })}
                    </div>

                    {/* 3. 買い目別の的中・収支サマリー */}
                    <div className="race-result-section-label">買い目別 的中・収支サマリー</div>
                    <div className="result-settlement-grid">
                      {settlementRows.map(({ key, label, item }) => {
                        const st = item?.status || 'SKIP'
                        const cardCls =
                          st === 'HIT'
                            ? 'is-hit'
                            : st === 'MISS'
                              ? 'is-miss'
                              : st === 'REFUND'
                                ? 'is-refund'
                                : 'is-skip'
                        const badgeCls =
                          st === 'HIT'
                            ? 'badge-result-hit'
                            : st === 'MISS'
                              ? 'badge-result-miss'
                              : st === 'REFUND'
                                ? 'badge-result-refund'
                                : 'badge-skip'
                        const badgeTxt =
                          st === 'HIT'
                            ? '的中'
                            : st === 'MISS'
                              ? '不的中'
                              : st === 'REFUND'
                                ? '返還'
                                : '見送り (SKIP)'
                        const profit = item?.profit_yen ?? 0
                        const profitSign = profit > 0 ? `+${profit.toLocaleString()}` : profit.toLocaleString()
                        return (
                          <div key={key} className={`result-settlement-card ${cardCls}`}>
                            <div className="result-settlement-top">
                              <span className="result-settlement-name">{label}</span>
                              <span className={`badge ${badgeCls}`}>{badgeTxt}</span>
                            </div>
                            <div className="result-settlement-detail mono">
                              {st === 'HIT' && (
                                <>
                                  <strong style={{ color: 'hsl(152, 72%, 24%)' }}>
                                    払戻 {item.return_yen.toLocaleString()}円
                                  </strong>
                                  <span>
                                    （投資 {item.stake_yen.toLocaleString()}円 / 収支 {profitSign}円）
                                  </span>
                                  {item.hit_combos.length > 0 && (
                                    <span>的中: {item.hit_combos.join(', ')}</span>
                                  )}
                                  {item.refund_yen > 0 && (
                                    <span>（返還 {item.refund_yen.toLocaleString()}円）</span>
                                  )}
                                </>
                              )}
                              {st === 'MISS' && (
                                <>
                                  <span>払戻 0円（投資 {item.stake_yen.toLocaleString()}円）</span>
                                  {item.refund_yen > 0 && (
                                    <span>（返還 {item.refund_yen.toLocaleString()}円）</span>
                                  )}
                                </>
                              )}
                              {st === 'REFUND' && (
                                <span>返還 {item.refund_yen.toLocaleString()}円（取消・除外／中止）</span>
                              )}
                              {st === 'SKIP' && <span>購入対象外</span>}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                )
              })()}

              {/* 予想印 簡易サマリーライン（◎・○・▲・△・☆）＋ 印別予測/実績複勝率 */}
              {raceMarks && raceMarks.summaryList.length > 0 && (
                <div className="mark-summary-strip" aria-label="予想印サマリー">
                  <div className="mark-summary-row">
                    {raceMarks.summaryList.map((m) => (
                      <span
                        key={`${m.mark}-${m.horseNum}`}
                        className="mark-summary-item"
                        title={`${m.label} / L4複勝 ${(m.l4FinalPlaceProb * 100).toFixed(1)}% / L3基礎複勝 ${(m.l3BasePlaceProb * 100).toFixed(1)}% / L4勝率 ${(m.l4FinalWinProb * 100).toFixed(1)}%`}
                      >
                        <span className={`mark-badge ${m.className}`} title={m.label}>
                          {m.mark}
                        </span>
                        <span className={`waku-badge waku-${m.frameNum || 'default'}`}>{m.horseNum}</span>
                        <span className="mark-summary-name">{m.horseName}</span>
                        <span className="mark-summary-prob mono">
                          複{(m.l4FinalPlaceProb * 100).toFixed(1)}%
                        </span>
                      </span>
                    ))}
                  </div>
                  {realizedMarkStats && (
                    <div className="mark-realized-bar" aria-label="印別実績複勝率">
                      <span className="mark-realized-title">
                        実績複勝率{realizedMarkStats.totalBase > 0 ? `（全${realizedMarkStats.totalBase}R）` : ''}：
                      </span>
                      {realizedMarkStats.items.map((st) => (
                        <span
                          key={st.key}
                          className="mark-realized-chip mono"
                          title={`${st.label}: 3着内 ${st.placeHits}/${st.races} (${st.placeRate.toFixed(1)}%) / 勝率 ${st.winRate.toFixed(1)}%`}
                        >
                          <span className={st.className} style={{ fontWeight: 800 }}>
                            {st.symbol}
                          </span>{' '}
                          <strong>{st.placeRate.toFixed(1)}%</strong>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* 過去同条件の決まり手・展開パターン照合 */}
              {selectedRace.course_pace_history && selectedRace.course_pace_history.summary_text && (
                <div className="course-history-strip">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <History size={14} color="var(--accent-turf)" />
                    <span
                      className={`badge ${getPacePatternBadgeClass(selectedRace.course_pace_history.pattern_code)}`}
                    >
                      {selectedRace.course_pace_history.pattern_label}
                    </span>
                    <span>{selectedRace.course_pace_history.summary_text}</span>
                  </div>
                  <div className="mono section-sub">
                    先行3着内 {(selectedRace.course_pace_history.front_top3_rate * 100).toFixed(0)}% / 差し{' '}
                    {(selectedRace.course_pace_history.closer_top3_rate * 100).toFixed(0)}% / 穴差し{' '}
                    {(selectedRace.course_pace_history.upset_closer_rate * 100).toFixed(0)}%
                  </div>
                </div>
              )}

              {/* 展開逆転・穴馬候補（最大1〜2頭・ヒモ/抑え専用） */}
              {selectedRace.upset_candidates && selectedRace.upset_candidates.length > 0 && (
                <div className="upset-box">
                  <div className="upset-box-header">
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 700, fontSize: 13 }}>
                      <Sparkles size={15} color="hsl(12, 78%, 40%)" />
                      研究・参考枠：展開逆転・穴馬ピックアップ（{selectedRace.upset_candidates.length}頭）
                      <span className="badge badge-skip" style={{ fontSize: 10 }}>自動購入対象外</span>
                    </div>
                    <span className="section-sub">※研究参考指標（自動購入はデフォルト除外 / --include-upset-bets 指定時のみ）</span>
                  </div>
                  {selectedRace.upset_candidates.map((u) => (
                    <div key={u.horse_num} className="upset-cand-row">
                      <div style={{ flex: 1, minWidth: 220 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', marginBottom: 4 }}>
                          <span className="box-num" style={{ background: 'hsl(12, 74%, 42%)' }}>
                            {u.horse_num}
                          </span>
                          <strong style={{ fontSize: 14 }}>{u.horse_name}</strong>
                          <span className="mono section-sub">
                            単勝 {u.win_odds > 0 ? `${u.win_odds.toFixed(1)}倍` : '-'}
                            {u.popularity ? ` (${u.popularity}人気)` : ''} /{' '}
                            {STYLE_JP[u.running_style || ''] || '-'}
                          </span>
                          <span className="badge-group">
                            {u.badges.map((b) => (
                              <span key={b} className={`badge ${getUpsetBadgeClass(b)}`}>
                                {b}
                              </span>
                            ))}
                          </span>
                        </div>
                        <div style={{ fontSize: 12, color: 'var(--text-primary)' }}>根拠：{u.summary}</div>
                      </div>
                      <div className="mono" style={{ textAlign: 'right', fontSize: 12 }}>
                        <div>L4勝率 {(u.l4_final_win_prob * 100).toFixed(1)}%</div>
                        <div>L4複勝 {(u.l4_final_place_prob * 100).toFixed(1)}%</div>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* EV厳選・推奨買い目（ワイド / 3連複F / 穴馬ヒモ・抑え / 単勝など） */}
              {selectedRace.optimal_bets.length > 0 && (
                <div>
                  <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <ShieldCheck size={15} color="var(--accent-turf)" />
                    期待値（EV）厳選・推奨買い目（{(selectedRace.simulation_summary?.n_trials ?? 5000).toLocaleString()}回MC直接同時確率 × 実オッズ）
                  </div>
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>券種 / 区分</th>
                          <th>組番</th>
                          <th className="num-right">MC的中確率</th>
                          <th className="num-right">netkeibaオッズ</th>
                          <th className="num-right">期待値 (EV)</th>
                          <th className="num-right">推奨配分</th>
                          <th>選出理由・バッジ</th>
                        </tr>
                      </thead>
                      <tbody>
                        {selectedRace.optimal_bets.slice(0, 12).map((t, idx) => (
                          <tr
                            key={`${t.bet_type}-${t.combination}-${idx}`}
                            className={t.is_upset_bet ? 'row-upset' : ''}
                          >
                            <td>
                              <span className="badge-group">
                                <span className={`badge ${t.is_upset_bet ? 'badge-upset' : 'badge-buy'}`}>
                                  {t.role && ROLE_JP[t.role] ? ROLE_JP[t.role] : BET_JP[t.bet_type] || t.bet_type}
                                </span>
                              </span>
                            </td>
                            <td className="mono" style={{ fontWeight: 700 }}>
                              {t.combination}
                            </td>
                            <td className="num-right mono">{(t.prob * 100).toFixed(1)}%</td>
                            <td className="num-right mono">{t.odds.toFixed(1)}倍</td>
                            <td className="num-right mono ev-high">{t.ev.toFixed(2)}</td>
                            <td className="num-right mono">{t.stake_yen.toLocaleString()}円</td>
                            <td className="wrap-cell">
                              {t.badges && t.badges.length > 0 && (
                                <div className="badge-group" style={{ marginBottom: t.reason ? 3 : 0 }}>
                                  {t.badges.map((b) => (
                                    <span key={b} className={`badge ${getUpsetBadgeClass(b)}`}>
                                      {b}
                                    </span>
                                  ))}
                                </div>
                              )}
                              {t.reason ? (
                                <div>{t.reason}</div>
                              ) : (
                                <span className="section-sub">定量EV厳選</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>

            {/* 展開シミュレーション＆L3 vs L4 確率グラフ */}
            <section className="panel">
              <div className="panel-header">
                <h3 className="panel-title">
                  Layer 4 展開シミュレーション（{(selectedRace.simulation_summary?.n_trials ?? 5000).toLocaleString()}回MC試走）＆ 確率シフト
                </h3>
                <span className="section-sub">枠順・脚質・馬群詰まりをMC内で一元計算（重複評価ゼロ）</span>
              </div>
              <div className="two-col-grid">
                <PaceMapSvg
                  horses={selectedRace.horses}
                  expectedPace={selectedRace.simulation_summary.expected_pace}
                  paceDist={selectedRace.simulation_summary.pace_distribution}
                  nTrials={selectedRace.simulation_summary.n_trials}
                />
                <div style={{ minHeight: 230 }}>
                  <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6 }}>
                    上位10頭：Layer 3基礎複勝率 vs Layer 4 MC最終複勝率 / 1着率 (%)
                  </div>
                  <ResponsiveContainer width="100%" height={225}>
                    <BarChart data={probChartData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} unit="%" />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="L3基礎複勝" fill="#94a3b8" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="L4最終複勝" fill="#1b6b47" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="L4最終勝率" fill="#d97706" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </section>

            {/* 全頭出馬表 */}
            <section className="panel">
              <div className="panel-header">
                <h3 className="panel-title">全頭出馬表（予想印・L3基礎 → L4最終確率・単勝EV・詰まり）</h3>
                <span className="section-sub">◎○▲△＝BOX5上位 / ☆＝展開逆転穴馬</span>
              </div>

              {/* PC版：高密度テーブル表示（最左列に予想印） */}
              <div className="table-wrap horse-table-desktop">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th style={{ textAlign: 'center' }}>印</th>
                      <th>枠/番</th>
                      <th>馬名 / 騎手 / 展開バッジ</th>
                      <th>脚質</th>
                      <th className="num-right">L3基礎勝率</th>
                      <th className="num-right">L4最終勝率</th>
                      <th className="num-right">L4最終複勝</th>
                      <th className="num-right">単勝オッズ</th>
                      <th className="num-right">単勝EV</th>
                      <th className="num-right">詰まりリスク</th>
                      <th>L2映像メモ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selectedRace.horses.map((h) => {
                      const markInfo = raceMarks?.byHorseNum.get(h.horse_num)
                      return (
                        <tr
                          key={h.horse_num}
                          className={h.in_box5 ? 'row-box5' : h.upset_flag ? 'row-upset' : ''}
                        >
                          <td style={{ textAlign: 'center' }}>
                            {markInfo ? (
                              <span
                                className={`mark-badge ${markInfo.className}`}
                                title={markInfo.label}
                                aria-label={markInfo.label}
                              >
                                {markInfo.mark}
                              </span>
                            ) : (
                              <span className="mark-none">-</span>
                            )}
                          </td>
                          <td>
                            <span className={`waku-badge waku-${h.frame_num || 'default'}`}>{h.horse_num}</span>
                          </td>
                          <td>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                              <span style={{ fontWeight: 700 }}>{h.horse_name}</span>
                              {h.upset_badges && h.upset_badges.length > 0 && (
                                <span className="badge-group">
                                  {h.upset_badges.map((b) => (
                                    <span key={b} className={`badge ${getUpsetBadgeClass(b)}`}>
                                      {b}
                                    </span>
                                  ))}
                                </span>
                              )}
                            </div>
                            <div className="section-sub">
                              {h.jockey_name} / {h.sex_age} / {h.weight_carried ?? '-'}kg
                            </div>
                            {h.upset_reasons && h.upset_reasons.length > 0 && (
                              <div style={{ fontSize: 11, color: 'hsl(12, 68%, 36%)', whiteSpace: 'normal', maxWidth: 280 }}>
                                {h.upset_reasons.join(' / ')}
                              </div>
                            )}
                          </td>
                          <td>{STYLE_JP[h.running_style || ''] || '-'}</td>
                          <td className="num-right mono">{(h.l3_base_win_prob * 100).toFixed(1)}%</td>
                          <td className="num-right mono" style={{ fontWeight: 700 }}>
                            {(h.l4_final_win_prob * 100).toFixed(1)}%
                          </td>
                          <td className="num-right mono">{(h.l4_final_place_prob * 100).toFixed(1)}%</td>
                          <td className="num-right mono">{h.win_odds > 0 ? `${h.win_odds.toFixed(1)}` : '-'}</td>
                          <td className={`num-right mono ${h.win_ev >= 1.15 ? 'ev-high' : ''}`}>
                            {h.win_ev > 0 ? h.win_ev.toFixed(2) : '-'}
                          </td>
                          <td className={`num-right mono ${h.traffic_risk >= 0.08 ? 'risk-high' : ''}`}>
                            {(h.traffic_risk * 100).toFixed(1)}%
                          </td>
                          <td>
                            {h.visual_note_decay?.active ? (
                              <span className="badge badge-visual">
                                {Math.round(h.visual_note_decay.weight * 100)}% {h.visual_note_decay.summary}
                              </span>
                            ) : (
                              <span className="section-sub">-</span>
                            )}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              {/* スマホ版（< 768px）：左右スクロール不要のコンパクトカード表示 */}
              <div className="horse-cards-mobile" aria-label="モバイル用全頭出馬表">
                {selectedRace.horses.map((h) => {
                  const markInfo = raceMarks?.byHorseNum.get(h.horse_num)
                  return (
                    <div
                      key={h.horse_num}
                      className={`horse-card-item ${h.in_box5 ? 'is-box5' : h.upset_flag ? 'is-upset' : ''}`}
                    >
                      <div className="horse-card-top">
                        <div className="horse-card-identity">
                          <span
                            className={`mark-badge ${markInfo ? markInfo.className : 'mark-none'}`}
                            title={markInfo?.label || ''}
                          >
                            {markInfo ? markInfo.mark : '・'}
                          </span>
                          <span className={`waku-badge waku-${h.frame_num || 'default'}`}>{h.horse_num}</span>
                          <div style={{ minWidth: 0 }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
                              <span className="horse-card-name">{h.horse_name}</span>
                              <span className="badge badge-pace-balanced" style={{ fontSize: 10, padding: '1px 5px' }}>
                                {STYLE_JP[h.running_style || ''] || '-'}
                              </span>
                            </div>
                            <div className="section-sub" style={{ fontSize: 11 }}>
                              {h.jockey_name} / {h.sex_age} / {h.weight_carried ?? '-'}kg
                            </div>
                          </div>
                        </div>

                        <div className="horse-card-probs mono">
                          <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--accent-turf)' }}>
                            複 {(h.l4_final_place_prob * 100).toFixed(1)}%
                          </div>
                          <div style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                            勝 {(h.l4_final_win_prob * 100).toFixed(1)}%
                          </div>
                        </div>
                      </div>

                      {h.upset_badges && h.upset_badges.length > 0 && (
                        <div className="badge-group" style={{ marginTop: 6 }}>
                          {h.upset_badges.map((b) => (
                            <span key={b} className={`badge ${getUpsetBadgeClass(b)}`}>
                              {b}
                            </span>
                          ))}
                        </div>
                      )}

                      {h.upset_reasons && h.upset_reasons.length > 0 && (
                        <div style={{ fontSize: 11, color: 'hsl(12, 68%, 36%)', marginTop: 4 }}>
                          {h.upset_reasons.join(' / ')}
                        </div>
                      )}

                      <div className="horse-card-bottom mono">
                        <span>単勝 {h.win_odds > 0 ? `${h.win_odds.toFixed(1)}倍` : '-'}</span>
                        <span className={h.win_ev >= 1.15 ? 'ev-high' : ''}>
                          EV {h.win_ev > 0 ? h.win_ev.toFixed(2) : '-'}
                        </span>
                        <span className={h.traffic_risk >= 0.08 ? 'risk-high' : ''}>
                          詰まり {(h.traffic_risk * 100).toFixed(0)}%
                        </span>
                        {h.visual_note_decay?.active && (
                          <span className="badge badge-visual">
                            L2 {Math.round(h.visual_note_decay.weight * 100)}%
                          </span>
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
            </section>
          </div>
        )}
      </div>
    </div>
  )
}
