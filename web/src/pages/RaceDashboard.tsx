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
import { RefreshCw, Filter, ShieldCheck } from 'lucide-react'
import type { PredictionsDocument, RacePrediction } from '../types'
import { PaceMapSvg } from '../components/PaceMapSvg'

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

  const buyCount = dateRaces.filter((r) => r.action === 'BUY').length
  const win5Count = dateRaces.filter((r) => r.is_win5_leg).length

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
          <div className="kpi-label">WIN5 対象レース</div>
          <div className="kpi-value mono">{win5Count} R</div>
          <div className="kpi-sub">1着確率特化モード連携</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">オッズ基準更新時刻</div>
          <div className="kpi-value mono" style={{ fontSize: 15 }}>
            {new Date(data.odds_updated_at || data.generated_at).toLocaleString('ja-JP')}
          </div>
          <div className="kpi-sub">netkeiba統一キャッシュ取得</div>
        </div>
      </div>

      {/* メイン2カラム：左レース一覧 / 右レース詳細 */}
      <div className="race-layout">
        <aside className="race-list" aria-label="レース一覧">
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
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span className="mono" style={{ fontWeight: 700, fontSize: 13 }}>
                      {r.venue} {r.race_no}R
                    </span>
                    {r.start_time && (
                      <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                        {r.start_time}
                      </span>
                    )}
                    {r.is_win5_leg && <span className="badge badge-win5">WIN5</span>}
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

              {/* EV厳選・推奨買い目（ワイド / 3連複F / 単勝など） */}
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
                          <th>券種</th>
                          <th>組番</th>
                          <th className="num-right">MC的中確率</th>
                          <th className="num-right">netkeibaオッズ</th>
                          <th className="num-right">期待値 (EV)</th>
                          <th className="num-right">推奨配分</th>
                        </tr>
                      </thead>
                      <tbody>
                        {selectedRace.optimal_bets.slice(0, 8).map((t, idx) => (
                          <tr key={`${t.bet_type}-${t.combination}-${idx}`}>
                            <td>
                              <span className="badge badge-buy">{BET_JP[t.bet_type] || t.bet_type}</span>
                            </td>
                            <td className="mono" style={{ fontWeight: 700 }}>
                              {t.combination}
                            </td>
                            <td className="num-right mono">{(t.prob * 100).toFixed(1)}%</td>
                            <td className="num-right mono">{t.odds.toFixed(1)}倍</td>
                            <td className="num-right mono ev-high">{t.ev.toFixed(2)}</td>
                            <td className="num-right mono">{t.stake_yen.toLocaleString()}円</td>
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
                <span className="section-sub">枠順・脚質・展開・馬群詰まりをMC内で一元計算（重複評価ゼロ）</span>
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
                <h3 className="panel-title">全頭出馬表（L3基礎確率 → L4最終確率・単勝EV・詰まりリスク）</h3>
                <span className="section-sub">緑背景＝3連複5頭BOX選出馬</span>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>枠/番</th>
                      <th>馬名 / 騎手</th>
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
                    {selectedRace.horses.map((h) => (
                      <tr key={h.horse_num} className={h.in_box5 ? 'row-box5' : ''}>
                        <td>
                          <span className={`waku-badge waku-${h.frame_num || 'default'}`}>{h.horse_num}</span>
                        </td>
                        <td>
                          <div style={{ fontWeight: 700 }}>{h.horse_name}</div>
                          <div className="section-sub">
                            {h.jockey_name} / {h.sex_age} / {h.weight_carried ?? '-'}kg
                          </div>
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
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}
      </div>
    </div>
  )
}
