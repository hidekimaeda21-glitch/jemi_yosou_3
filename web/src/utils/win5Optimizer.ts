import type { Win5Leg, Win5Preset } from '../types'

export interface Win5TierSpec {
  key: string
  shortLabel: string
  label: string
  maxPoints: number
}

export const WIN5_SEVEN_TIERS: Win5TierSpec[] = [
  { key: 'ultra_light', shortLabel: '超省エネ', label: '超省エネ (最大8点)', maxPoints: 8 },
  { key: 'light', shortLabel: '省エネ', label: '省エネ (最大16点)', maxPoints: 16 },
  { key: 'entry', shortLabel: 'ライト', label: 'ライト (最大24点)', maxPoints: 24 },
  { key: 'middle', shortLabel: 'ミドル', label: 'ミドル (最大32点)', maxPoints: 32 },
  { key: 'standard', shortLabel: '標準', label: '標準 (最大48点)', maxPoints: 48 },
  { key: 'semi_high', shortLabel: '準勝負', label: '準勝負 (最大64点)', maxPoints: 64 },
  { key: 'high', shortLabel: '勝負', label: '勝負 (最大96点)', maxPoints: 96 },
]

/**
 * Python の win5_engine._optimize_leg_counts と完全同一の厳密大域最適化ソルバー。
 * 制約 prod(k_j) <= maxPoints の下で 5レース完全的中確率を最大化するフォーメーションをリアルタイム算出する。
 * 探索空間は最大 6^5 = 7,776 通りのため 1ms 未満で完了する。
 */
export function optimizeWin5Formation(
  legs: Win5Leg[],
  maxPoints: number,
  options?: {
    maxPerLeg?: number
    unitYen?: number
    label?: string
    shortLabel?: string
  },
): Win5Preset {
  const clampedMaxPoints = Math.max(1, Math.min(Math.round(maxPoints), 96))
  const maxPerLeg = options?.maxPerLeg ?? 6
  const unitYen = options?.unitYen ?? 100
  const label = options?.label ?? `カスタム（最大${clampedMaxPoints}点）`
  const shortLabel = options?.shortLabel ?? 'カスタム'

  const targetLegs = legs.slice(0, 5)
  const nLegs = targetLegs.length
  if (nLegs !== 5) {
    return {
      label,
      short_label: shortLabel,
      max_points: clampedMaxPoints,
      budget_yen: 0,
      points: 0,
      counts_per_leg: [],
      selections: [],
      est_hit_prob: 0,
    }
  }

  const cumProbs: number[][] = []
  const sortedNums: number[][] = []
  const maxKs: number[] = []

  for (const leg of targetLegs) {
    const sortedCands = [...leg.candidates].sort((a, b) => b.l4_final_win_prob - a.l4_final_win_prob)
    const limit = Math.min(maxPerLeg, sortedCands.length)
    if (limit === 0) {
      return {
        label,
        short_label: shortLabel,
        max_points: clampedMaxPoints,
        budget_yen: 0,
        points: 0,
        counts_per_leg: Array(nLegs).fill(0),
        selections: Array.from({ length: nLegs }, () => []),
        est_hit_prob: 0,
      }
    }
    const cList: number[] = []
    let running = 0
    for (let i = 0; i < limit; i++) {
      running += Math.max(sortedCands[i].l4_final_win_prob, 1e-6)
      cList.push(Math.min(running, 1.0))
    }
    cumProbs.push(cList)
    sortedNums.push(sortedCands.map((c) => c.horse_num))
    maxKs.push(limit)
  }

  let bestCounts = Array(nLegs).fill(1)
  let bestHitProb = -1
  let bestPoints = 1

  const currentCounts = Array(nLegs).fill(1)

  const search = (legIdx: number, accPoints: number, accProb: number) => {
    if (legIdx === nLegs) {
      if (
        accProb > bestHitProb + 1e-12 ||
        (Math.abs(accProb - bestHitProb) <= 1e-12 && accPoints < bestPoints)
      ) {
        bestHitProb = accProb
        bestPoints = accPoints
        bestCounts = [...currentCounts]
      }
      return
    }
    const maxK = maxKs[legIdx]
    const legCum = cumProbs[legIdx]
    for (let k = 1; k <= maxK; k++) {
      const nextPts = accPoints * k
      if (nextPts > clampedMaxPoints) break
      currentCounts[legIdx] = k
      search(legIdx + 1, nextPts, accProb * legCum[k - 1])
    }
  }

  search(0, 1, 1.0)

  const selections: number[][] = []
  let calcPoints = 1
  for (let i = 0; i < nLegs; i++) {
    const sel = sortedNums[i].slice(0, bestCounts[i]).sort((a, b) => a - b)
    selections.push(sel)
    calcPoints *= sel.length
  }

  return {
    label,
    short_label: shortLabel,
    max_points: clampedMaxPoints,
    budget_yen: calcPoints * unitYen,
    points: calcPoints,
    counts_per_leg: bestCounts,
    selections,
    est_hit_prob: Number(Math.max(bestHitProb, 0).toFixed(5)),
  }
}
