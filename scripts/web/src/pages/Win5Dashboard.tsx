import React, { useMemo, useState } from 'react'
import { Minus, Plus, SlidersHorizontal, Trophy } from 'lucide-react'
import type { Win5Document, Win5Preset } from '../types'
import { WIN5_SEVEN_TIERS, optimizeWin5Formation } from '../utils/win5Optimizer'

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
  const defaultKey = data?.default_preset && data.presets[data.default_preset] ? data.default_preset : 'middle'
  const [selectionMode, setSelectionMode] = useState<'preset' | 'custom'>('preset')
  const [selectedPresetKey, setSelectedPresetKey] = useState<string>(defaultKey)
  const [customMaxPoints, setCustomMaxPoints] = useState<number>(32)

  // 7段階プリセットを必ず用意（JSONに存在すればそれを採用、なければTypeScriptソルバーで補完）
  const sevenTierPresets = useMemo(() => {
    if (!data || data.legs.length === 0) return []
    return WIN5_SEVEN_TIERS.map((tier) => {
      const fromJson = data.presets[tier.key]
      const preset: Win5Preset = fromJson
        ? {
            ...fromJson,
            short_label: fromJson.short_label || tier.shortLabel,
            max_points: fromJson.max_points || tier.maxPoints,
          }
        : optimizeWin5Formation(data.legs, tier.maxPoints, {
            label: tier.label,
            shortLabel: tier.shortLabel,
          })
      return { tier, preset }
    })
  }, [data])

  // カスタム刻み調整時のリアルタイム大域最適化計算（1ms未満）
  const customPreset = useMemo(() => {
    if (!data || data.legs.length === 0) return null
    return optimizeWin5Formation(data.legs, customMaxPoints, {
      label: `カスタム（最大${customMaxPoints}点）`,
      shortLabel: 'カスタム',
    })
  }, [data, customMaxPoints])

  if (!data || data.legs.length === 0) {
    return (
      <div className="panel empty-state">
        <p>WIN5 対象レースデータ（win5.json）がありません。日曜開催日を含めて予測を実行してください。</p>
      </div>
    )
  }

  const matchedTier =
    sevenTierPresets.find((x) => x.tier.key === selectedPresetKey) ||
    sevenTierPresets.find((x) => x.tier.key === 'middle') ||
    sevenTierPresets[0]

  const activePreset: Win5Preset | undefined =
    selectionMode === 'custom' && customPreset ? customPreset : matchedTier?.preset

  const handleSelectPreset = (key: string, maxPoints: number) => {
    setSelectionMode('preset')
    setSelectedPresetKey(key)
    setCustomMaxPoints(maxPoints)
  }

  const handleCustomPointsChange = (nextVal: number) => {
    const clamped = Math.max(1, Math.min(96, Math.round(nextVal)))
    setSelectionMode('custom')
    setCustomMaxPoints(clamped)
  }

  return (
    <div>
      {/* 7段階プリセット＆カスタム刻み調整コントロール */}
      <section className="win5-control-panel">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Trophy size={18} color="var(--accent-turf)" />
            <div>
              <div style={{ fontWeight: 700, fontSize: 15 }}>WIN5 1着確率特化モード（{data.target_date}）</div>
              <div className="section-sub">
                Layer 4 最終1着確率から、上限点数内で5レース完全的中確率を大域最適化したフォーメーション
              </div>
            </div>
          </div>
          <span className="badge badge-buy">
            {selectionMode === 'custom' ? `カスタム上限 ${customMaxPoints}点` : `プリセット: ${matchedTier?.tier.shortLabel}`}
          </span>
        </div>

        {/* 7段階プリセットグリッド（モバイル2列・PC7列） */}
        <div className="win5-preset-grid" role="tablist" aria-label="WIN5 7段階予算プリセット">
          {sevenTierPresets.map(({ tier, preset }) => {
            const isActive = selectionMode === 'preset' && matchedTier?.tier.key === tier.key
            const displayCost = tier.maxPoints * 100
            return (
              <button
                key={tier.key}
                id={`win5-preset-${tier.key}`}
                type="button"
                role="tab"
                aria-selected={isActive}
                className={`win5-preset-btn ${isActive ? 'active' : ''}`}
                onClick={() => handleSelectPreset(tier.key, tier.maxPoints)}
              >
                <span className="win5-preset-title">
                  <span>{tier.shortLabel}</span>
                  {tier.key === 'middle' && (
                    <span
                      className="mono"
                      style={{
                        fontSize: 10,
                        padding: '1px 5px',
                        borderRadius: 4,
                        background: isActive ? 'rgba(255,255,255,0.2)' : 'var(--accent-buy-bg)',
                        color: isActive ? '#fff' : 'var(--accent-buy)',
                      }}
                    >
                      推奨
                    </span>
                  )}
                </span>
                <span className="win5-preset-meta">最大{tier.maxPoints}点（実{preset.points}点）</span>
                <span className="win5-preset-price">{displayCost.toLocaleString()}円</span>
              </button>
            )
          })}
        </div>

        {/* 任意の上限点数（1〜96点）カスタム刻み調整 */}
        <div className={`win5-custom-bar ${selectionMode === 'custom' ? 'is-custom' : ''}`}>
          <div className="win5-custom-top">
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 700, fontSize: 13 }}>
              <SlidersHorizontal size={15} color="var(--accent-turf)" />
              カスタム刻み調整（1〜96点・リアルタイム大域最適化）
            </div>
            <div className="mono" style={{ fontSize: 13, fontWeight: 700 }}>
              指定上限:{' '}
              <span style={{ color: 'var(--accent-turf)', fontSize: 15 }}>{customMaxPoints} 点</span>
              {activePreset && (
                <span className="section-sub" style={{ marginLeft: 8, fontWeight: 500 }}>
                  → 最適 {activePreset.points}点（{activePreset.budget_yen.toLocaleString()}円）
                </span>
              )}
            </div>
          </div>

          <div className="win5-slider-row">
            <button
              id="win5-custom-minus"
              type="button"
              className="win5-step-btn"
              aria-label="上限点数を1点減らす"
              disabled={customMaxPoints <= 1}
              onClick={() => handleCustomPointsChange(customMaxPoints - 1)}
            >
              <Minus size={15} />
            </button>
            <input
              id="win5-custom-slider"
              type="range"
              className="win5-range"
              min={1}
              max={96}
              step={1}
              value={customMaxPoints}
              aria-label="WIN5上限点数スライダー"
              onChange={(e) => handleCustomPointsChange(Number(e.target.value))}
            />
            <button
              id="win5-custom-plus"
              type="button"
              className="win5-step-btn"
              aria-label="上限点数を1点増やす"
              disabled={customMaxPoints >= 96}
              onClick={() => handleCustomPointsChange(customMaxPoints + 1)}
            >
              <Plus size={15} />
            </button>
          </div>
          <div className="win5-range-ticks mono">
            <span>1点</span>
            <span>16点</span>
            <span>32点</span>
            <span>48点</span>
            <span>64点</span>
            <span>96点</span>
          </div>
        </div>
      </section>

      {/* 選択中プリセット / カスタム KPI */}
      {activePreset && (
        <div className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">選択プリセット</div>
            <div className="kpi-value" style={{ fontSize: 18 }}>
              {activePreset.label}
            </div>
            <div className="kpi-sub mono">
              配分頭数: {(activePreset.counts_per_leg || activePreset.selections.map((s) => s.length)).join(' × ')}
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">合計買い目点数</div>
            <div className="kpi-value mono">{activePreset.points.toLocaleString()} 点</div>
            <div className="kpi-sub">上限 {activePreset.max_points ?? customMaxPoints}点以内（100円単位）</div>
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
                      <div
                        className="mono"
                        style={{
                          fontWeight: 700,
                          fontSize: 13,
                          color: isPicked ? 'var(--accent-turf)' : 'var(--text-primary)',
                        }}
                      >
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
