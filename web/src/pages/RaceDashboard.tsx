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
  Filter,
  History,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import type { PredictionsDocument, RacePrediction } from '../types'
import { PaceMapSvg } from '../components/PaceMapSvg'
import { computeRaceMarks } from '../utils/horseMarks'

interface Props {
  data: PredictionsDocument | null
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

export const RaceDashboard: React.FC<Props> = ({ data, onRefreshOdds, refreshing, apiAvailable }) => {
  const dates = data?.available_dates?.length ? data.available_dates : data?.race_date ? [data.race_date] : []
  const [selectedDate, setSelectedDate] = useState<string>(dates[dates.length - 1] || '')
  const [selectedVenue, setSelectedVenue] = useState<string>('ALL')
  const [buyOnly, setBuyOnly] = useState<boolean>(false)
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
      if (buyOnly && r.action !== 'BUY') return false
      return true
    })
  }, [dateRaces, selectedVenue, buyOnly])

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

  const buyCount = dateRaces.filter((r) => r.action === 'BUY').length
  const win5Count = dateRaces.filter((r) => r.is_win5_leg).length
  const upsetBetTotal = dateRaces.reduce((acc, r) => acc + (r.upset_bets?.length || 0), 0)
  const upsetCandTotal = dateRaces.reduce((acc, r) => acc + (r.upset_candidates?.length || 0), 0)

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

        <div className="pill-group">
          <button
            id="toggle-buy-only"
            className={`action-btn ${buyOnly ? 'primary' : ''}`}
            onClick={() => setBuyOnly((b) => !b)}
          >
            <Filter size={14} />
            BUYのみ ({buyCount}R)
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

      {/* サマリーKPI */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">開催日 / 対象レース</div>
          <div className="kpi-value mono">{dateRaces.length} R</div>
          <div className="kpi-sub">{activeDate}（9R〜12R厳選）</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">科学的 BUY 判定</div>
          <div className="kpi-value mono positive">{buyCount} R</div>
          <div className="kpi-sub">
            SKIP {dateRaces.length - buyCount}R（EV閾値 {data.ev_policy?.sanrenpuku_box5_ev_threshold ?? 1.8}）
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">展開逆転 穴馬 / ヒモEV</div>
          <div className="kpi-value mono">{upsetCandTotal} 頭</div>
          <div className="kpi-sub">
            EV通過ヒモ・抑え {upsetBetTotal}点（EV≧{data.ev_policy?.upset_ev_threshold ?? 1.5}）
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">WIN5 / オッズ更新</div>
          <div className="kpi-value mono" style={{ fontSize: 15 }}>
            WIN5 {win5Count}R
          </div>
          <div className="kpi-sub">
            {new Date(data.odds_updated_at || data.generated_at).toLocaleString('ja-JP')}
          </div>
        </div>
      </div>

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
              {filteredRaces.map((r) => (
                <option key={r.race_id} value={r.race_id}>
                  {r.venue}
                  {r.race_no}R {r.race_name} [{r.action} / Rank {r.rank}]
                </option>
              ))}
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
                  {r.action === 'BUY' && <span className="mobile-chip-buy">BUY</span>}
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
            filteredRaces.map((r) => (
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
                    {(r.upset_candidates?.length || 0) > 0 && (
                      <span className="badge badge-upset">穴{r.upset_candidates?.length}</span>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 4 }}>
                    <span className={`badge badge-rank-${r.rank}`}>Rank {r.rank}</span>
                    <span className={`badge ${r.action === 'BUY' ? 'badge-buy' : 'badge-skip'}`}>{r.action}</span>
                  </div>
                </div>
                <div className="race-title">{r.race_name}</div>
                <div className="race-meta" style={{ marginBottom: 8 }}>
                  <span>
                    {SURFACE_JP[r.surface] || r.surface} {r.distance}m
                  </span>
                  <span>{r.grade_class}</span>
                  <span>{r.field_size}頭</span>
                  <span className="mono">
                    BOX EV <strong>{r.baseline_bet.expected_value.toFixed(2)}</strong>
                  </span>
                </div>
                <div className="box-strip">
                  <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>BOX5:</span>
                  {r.box_numbers.map((n) => (
                    <span key={n} className="box-num">
                      {n}
                    </span>
                  ))}
                </div>
              </button>
            ))
          )}
        </aside>

        {/* 右ペイン：選択レース詳細 */}
        {selectedRace && (
          <div>
            {/* レースヘッダ＆推奨買い目 */}
            <section className="panel">
              <div className="panel-header">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 4 }}>
                    <span className={`badge ${selectedRace.action === 'BUY' ? 'badge-buy' : 'badge-skip'}`}>
                      {selectedRace.action}
                    </span>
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
                <div style={{ textAlign: 'right' }}>
                  <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginBottom: 4 }}>
                    3連複5頭BOX（1,000円固定）
                  </div>
                  <div className="box-strip" style={{ justifyContent: 'flex-end' }}>
                    {selectedRace.box_numbers.map((n) => (
                      <span key={n} className="box-num">
                        {n}
                      </span>
                    ))}
                  </div>
                  <div className="mono" style={{ fontSize: 12, marginTop: 4 }}>
                    期待値 EV:{' '}
                    <strong className={selectedRace.baseline_bet.expected_value >= 1.8 ? 'ev-high' : ''}>
                      {selectedRace.baseline_bet.expected_value.toFixed(2)}
                    </strong>{' '}
                    / MC的中率 {(selectedRace.baseline_bet.hit_prob * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              {/* 予想印 簡易サマリーライン（◎・○・▲・△・☆） */}
              {raceMarks && raceMarks.summaryList.length > 0 && (
                <div className="mark-summary-strip" aria-label="予想印サマリー">
                  {raceMarks.summaryList.map((m) => (
                    <span key={`${m.mark}-${m.horseNum}`} className="mark-summary-item">
                      <span className={`mark-badge ${m.className}`} title={m.label}>
                        {m.mark}
                      </span>
                      <span className={`waku-badge waku-${m.frameNum || 'default'}`}>{m.horseNum}</span>
                      <span className="mark-summary-name">{m.horseName}</span>
                    </span>
                  ))}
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
                      展開逆転・穴馬ピックアップ（{selectedRace.upset_candidates.length}頭）
                    </div>
                    <span className="section-sub">※軸馬にはせず3連複3列目ヒモ・抑えワイド専用（EV≧1.50厳選）</span>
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

              {selectedRace.skip_reason && (
                <div
                  style={{
                    padding: '8px 12px',
                    background: 'var(--accent-skip-bg)',
                    borderRadius: 6,
                    fontSize: 12,
                    marginBottom: 12,
                  }}
                >
                  SKIP理由：{selectedRace.skip_reason}
                </div>
              )}

              {/* EV厳選・推奨買い目（ワイド / 3連複F / 穴馬ヒモ・抑え / 単勝など） */}
              {selectedRace.optimal_bets.length > 0 && (
                <div>
                  <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <ShieldCheck size={15} color="var(--accent-turf)" />
                    期待値（EV）厳選・推奨買い目（1,000回MC直接同時確率 × 実オッズ）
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
                <h3 className="panel-title">Layer 4 展開シミュレーション（1,000回MC試走）＆ 確率シフト</h3>
                <span className="section-sub">枠順・脚質・過去同条件展開・馬群詰まりをMC内で一元計算（重複評価ゼロ）</span>
              </div>
              <div className="two-col-grid">
                <PaceMapSvg
                  horses={selectedRace.horses}
                  expectedPace={selectedRace.simulation_summary.expected_pace}
                  paceDist={selectedRace.simulation_summary.pace_distribution}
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
