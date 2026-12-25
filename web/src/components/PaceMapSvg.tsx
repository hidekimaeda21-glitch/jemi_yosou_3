import React from 'react'
import type { HorsePrediction } from '../types'

interface Props {
  horses: HorsePrediction[]
  expectedPace: string
  paceDist: { SLOW: number; MIDDLE: number; HIGH: number }
  nTrials?: number
}

const FRAME_COLORS: Record<number, { bg: string; fg: string; stroke: string }> = {
  1: { bg: '#ffffff', fg: '#111827', stroke: '#94a3b8' },
  2: { bg: '#1e293b', fg: '#ffffff', stroke: '#0f172a' },
  3: { bg: '#dc2626', fg: '#ffffff', stroke: '#991b1b' },
  4: { bg: '#2563eb', fg: '#ffffff', stroke: '#1d4ed8' },
  5: { bg: '#eab308', fg: '#111827', stroke: '#ca8a04' },
  6: { bg: '#16a34a', fg: '#ffffff', stroke: '#15803d' },
  7: { bg: '#ea580c', fg: '#ffffff', stroke: '#c2410c' },
  8: { bg: '#ec4899', fg: '#ffffff', stroke: '#be185d' },
}

const PACE_LABELS: Record<string, string> = {
  SLOW: 'スロー想定',
  MIDDLE_SLOW: 'ややスロー',
  MIDDLE: 'ミドル想定',
  MIDDLE_HIGH: 'ややハイ',
  HIGH: 'ハイペース想定',
}

export const PaceMapSvg: React.FC<Props> = ({ horses, expectedPace, paceDist, nTrials }) => {
  const width = 620
  const height = 210
  const padL = 44
  const padR = 44
  const padT = 30
  const padB = 34
  const innerW = width - padL - padR
  const innerH = height - padT - padB

  const maxFrame = Math.max(8, ...horses.map((h) => h.frame_num || 4))

  // early_speed_index: 0.0(逃げ=右側ゴールに近い) 〜 1.0(追込=左側)
  const slowPct = Math.round((paceDist.SLOW || 0) * 100)
  const midPct = Math.round((paceDist.MIDDLE || 0) * 100)
  const highPct = Math.max(0, 100 - slowPct - midPct)

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
        <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-primary)' }}>
          {(nTrials ?? 5000).toLocaleString()}回MC 想定ペース分布：{PACE_LABELS[expectedPace] || expectedPace}
        </span>
        <span className="section-sub mono">
          S {slowPct}% / M {midPct}% / H {highPct}%
        </span>
      </div>
      <div className="pace-bar" aria-label="想定ペース分布">
        {slowPct > 5 && (
          <div className="pace-slow" style={{ width: `${slowPct}%` }}>
            SLOW {slowPct}%
          </div>
        )}
        {midPct > 5 && (
          <div className="pace-mid" style={{ width: `${midPct}%` }}>
            MID {midPct}%
          </div>
        )}
        {highPct > 5 && (
          <div className="pace-high" style={{ width: `${highPct}%` }}>
            HIGH {highPct}%
          </div>
        )}
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{
          width: '100%',
          height: 'auto',
          background: 'hsl(150, 32%, 95%)',
          borderRadius: 10,
          border: '1px solid var(--border-subtle)',
        }}
        role="img"
        aria-label="展開隊列ポジションマップ"
      >
        {/* ゾーン背景帯 */}
        <line x1={padL + innerW * 0.25} y1={padT} x2={padL + innerW * 0.25} y2={height - padB} stroke="#cbd5e1" strokeDasharray="4 4" />
        <line x1={padL + innerW * 0.55} y1={padT} x2={padL + innerW * 0.55} y2={height - padB} stroke="#cbd5e1" strokeDasharray="4 4" />
        <line x1={padL + innerW * 0.80} y1={padT} x2={padL + innerW * 0.80} y2={height - padB} stroke="#cbd5e1" strokeDasharray="4 4" />

        {/* ラベル */}
        <text x={padL + innerW * 0.12} y={18} fontSize="11" fill="#475569" textAnchor="middle" fontWeight="600">
          追込
        </text>
        <text x={padL + innerW * 0.40} y={18} fontSize="11" fill="#475569" textAnchor="middle" fontWeight="600">
          差し
        </text>
        <text x={padL + innerW * 0.67} y={18} fontSize="11" fill="#475569" textAnchor="middle" fontWeight="600">
          先行
        </text>
        <text x={padL + innerW * 0.90} y={18} fontSize="11" fill="#0f5132" textAnchor="middle" fontWeight="700">
          逃げ → 進行方向
        </text>

        {/* 内ラチ / 外ラチ表記 */}
        <text x={12} y={padT + 14} fontSize="10" fill="#64748b">
          外
        </text>
        <text x={12} y={height - padB - 4} fontSize="10" fill="#64748b">
          内
        </text>
        <line x1={padL} y1={height - padB} x2={width - padR} y2={height - padB} stroke="#15803d" strokeWidth="2" />

        {horses.map((h) => {
          const early = h.early_speed_index ?? 0.5
          // 逃げ(0.0)が右、追込(1.0)が左
          const x = padL + (1.0 - Math.min(Math.max(early, 0.03), 0.97)) * innerW
          // 枠番が大きいほど外(上)、内枠(1)ほど内ラチ(下)
          const frame = h.frame_num || 4
          const yNorm = (frame - 1) / Math.max(maxFrame - 1, 1)
          // 同枠内の微細オフセットで重なりを軽減
          const jitter = ((h.horse_num % 3) - 1) * 6
          const y = height - padB - 10 - yNorm * (innerH - 20) + jitter
          const palette = FRAME_COLORS[frame] || { bg: '#64748b', fg: '#ffffff', stroke: '#334155' }
          const highRisk = h.traffic_risk >= 0.08

          return (
            <g key={h.horse_num}>
              {highRisk && (
                <circle cx={x} cy={y} r={16} fill="none" stroke="#dc2626" strokeWidth="2" strokeDasharray="3 2" />
              )}
              <circle cx={x} cy={y} r={12} fill={palette.bg} stroke={palette.stroke} strokeWidth="1.5" />
              <text
                x={x}
                y={y + 4}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill={palette.fg}
                style={{ fontFamily: 'var(--font-mono)' }}
              >
                {h.horse_num}
              </text>
            </g>
          )
        })}

        <text x={padL} y={height - 10} fontSize="10" fill="#475569">
          ※ 赤点線リング：内枠後方×多頭数による進路詰まりリスク ≥ 8%
        </text>
      </svg>
    </div>
  )
}
