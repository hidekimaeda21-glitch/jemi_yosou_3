import React, { useState } from 'react'
import { Trophy } from 'lucide-react'
import type { Win5Document } from '../types'

interface Props {
  data: Win5Document | null
}

const STYLE_JP: Record<string, string> = {
  NIGE: '逃げ',
  SENKO: '先行',
  SASHI: '差し',
  OIKOMI: '追込',
}

export const Win5Dashboard: React.FC<Props> = ({ data }) => {
  const presetKeys = data ? Object.keys(data.presets) : []
  const [selectedPresetKey, setSelectedPresetKey] = useState<string>(
    presetKeys.includes('standard') ? 'standard' : presetKeys[0] || '',
  )

  if (!data || data.legs.length === 0) {
    return (
      <div className="panel empty-state">
        <p>WIN5 対象レースデータ（win5.json）がありません。日曜開催日を含めて予測を実行してください。</p>
      </div>
    )
  }

  const activeKey = data.presets[selectedPresetKey] ? selectedPresetKey : presetKeys[0]
  const activePreset = data.presets[activeKey]

  return (
    <div>
      {/* プリセット切替コントロール */}
      <div className="controls-bar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <Trophy size={18} color="var(--accent-turf)" />
          <div>
            <div style={{ fontWeight: 700, fontSize: 15 }}>WIN5 1着確率特化モード（{data.target_date}）</div>
            <div className="section-sub">
              Layer 4 最終1着確率から、点数上限内で5レース完全的中確率を大域最適化したフォーメーション
            </div>
          </div>
        </div>

        <div className="pill-group" role="tablist" aria-label="WIN5予算別プリセット">
          {presetKeys.map((k) => {
            const p = data.presets[k]
            return (
              <button
                key={k}
                id={`win5-preset-${k}`}
                className={`pill-btn ${activeKey === k ? 'active' : ''}`}
                onClick={() => setSelectedPresetKey(k)}
              >
                {p.label} / {p.budget_yen.toLocaleString()}円
              </button>
            )
          })}
        </div>
      </div>

      {/* 選択中プリセット KPI */}
      {activePreset && (
        <div className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">選択プリセット</div>
            <div className="kpi-value" style={{ fontSize: 18 }}>
              {activePreset.label}
            </div>
            <div className="kpi-sub">
              配分頭数: {(activePreset.counts_per_leg || activePreset.selections.map((s) => s.length)).join(' × ')}
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">合計買い目点数</div>
            <div className="kpi-value mono">{activePreset.points.toLocaleString()} 点</div>
            <div className="kpi-sub">100円単位</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">合計投資予算</div>
            <div className="kpi-value mono">{activePreset.budget_yen.toLocaleString()} 円</div>
            <div className="kpi-sub">予算内大域最適解</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">5レース推定的中確率</div>
            <div className="kpi-value mono positive">{(activePreset.est_hit_prob * 100).toFixed(2)} %</div>
            <div className="kpi-sub">独立積ベース（L4 1着確率）</div>
          </div>
        </div>
      )}

      {/* 5レース並列カード */}
      <div className="win5-grid">
        {data.legs.map((leg, legIdx) => {
          const pickedNums = new Set(activePreset?.selections?.[legIdx] || [])
          const legCoverProb = leg.candidates
            .filter((c) => pickedNums.has(c.horse_num))
            .reduce((acc, c) => acc + c.l4_final_win_prob, 0)

          return (
            <section key={leg.race_id} className="win5-leg">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                <span className="badge badge-win5">WIN5-{leg.leg_index}</span>
                <span className="mono section-sub">{leg.start_time}</span>
              </div>
              <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 2 }}>
                {leg.venue} {leg.race_no}R {leg.race_name}
              </div>
              <div className="section-sub mono" style={{ marginBottom: 10 }}>
                選出 {pickedNums.size}頭 / カバー勝率 {(legCoverProb * 100).toFixed(1)}%
              </div>

              {leg.candidates.slice(0, 6).map((c) => {
                const isPicked = pickedNums.has(c.horse_num)
                return (
                  <div key={c.horse_num} className={`win5-cand ${isPicked ? 'picked' : ''}`}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                      <span className={`waku-badge waku-${c.frame_num || 'default'}`}>{c.horse_num}</span>
                      <div style={{ minWidth: 0 }}>
                        <div
                          style={{
                            fontWeight: isPicked ? 700 : 500,
                            fontSize: 13,
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {c.horse_name}
                        </div>
                        <div className="section-sub" style={{ fontSize: 11 }}>
                          {c.jockey_name} / {STYLE_JP[c.running_style || ''] || '-'}
                        </div>
                      </div>
                    </div>
                    <div style={{ textAlign: 'right', flexShrink: 0 }}>
                      <div className="mono" style={{ fontWeight: 700, fontSize: 13, color: isPicked ? 'var(--accent-turf)' : 'var(--text-primary)' }}>
                        {(c.l4_final_win_prob * 100).toFixed(1)}%
                      </div>
                      <div className="mono section-sub" style={{ fontSize: 11 }}>
                        {c.win_odds > 0 ? `${c.win_odds.toFixed(1)}倍` : '-'}
                      </div>
                    </div>
                  </div>
                )
              })}
            </section>
          )
        })}
      </div>
    </div>
  )
}
