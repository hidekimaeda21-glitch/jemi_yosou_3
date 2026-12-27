import type { HorsePrediction, RacePrediction } from '../types'

export type HorseMark = '◎' | '○' | '▲' | '△' | '☆' | ''
export type HorseMarkKey = 'honmei' | 'taikou' | 'tanana' | 'renshita1' | 'renshita2' | 'ana'

export interface HorseMarkEntry {
  markKey: HorseMarkKey
  mark: HorseMark
  label: string
  className: string
  horseNum: number
  horseName: string
  frameNum: number | null
  order: number
  l3BasePlaceProb: number
  l4FinalPlaceProb: number
  l4FinalWinProb: number
}

const BOX5_MARKS: Array<{ markKey: HorseMarkKey; mark: HorseMark; label: string; className: string }> = [
  { markKey: 'honmei', mark: '◎', label: '本命', className: 'mark-honmei' },
  { markKey: 'taikou', mark: '○', label: '対抗', className: 'mark-taikou' },
  { markKey: 'tanana', mark: '▲', label: '単穴', className: 'mark-tanana' },
  { markKey: 'renshita1', mark: '△', label: '連下1', className: 'mark-renshita' },
  { markKey: 'renshita2', mark: '△', label: '連下2', className: 'mark-renshita' },
]

function rankScore(h: HorsePrediction): number {
  return 0.5 * h.l4_final_win_prob + 0.5 * h.l4_final_place_prob
}

/**
 * Layer 4最終勝率・複勝率・3連複5頭BOX選出馬・展開逆転穴馬から、
 * 各馬の予想印（◎・○・▲・△・△・☆）を一貫したルールで自動割り当てする。
 */
export function computeRaceMarks(race: RacePrediction): {
  byHorseNum: Map<number, HorseMarkEntry>
  summaryList: HorseMarkEntry[]
} {
  const byHorseNum = new Map<number, HorseMarkEntry>()
  const horseMap = new Map<number, HorsePrediction>()
  for (const h of race.horses) {
    horseMap.set(h.horse_num, h)
  }

  // 1. ワイド◎軸流し3点（◎→○▲△）および3連複5頭BOX（◎○▲△△）と100%一致する順序で上位5頭へ印を付与
  const wn3 = race.wide_nagashi3_bet
  const priorityNums: number[] = []
  if (wn3?.axis_horse_num != null) {
    priorityNums.push(wn3.axis_horse_num)
  }
  if (Array.isArray(wn3?.partner_horse_nums)) {
    for (const p of wn3.partner_horse_nums) {
      if (!priorityNums.includes(p)) priorityNums.push(p)
    }
  }

  const boxNums = Array.isArray(race.box_numbers) ? race.box_numbers : []
  const priorityHorses = priorityNums
    .map((n) => horseMap.get(n))
    .filter((h): h is HorsePrediction => Boolean(h))
  const prioritySet = new Set(priorityHorses.map((h) => h.horse_num))

  const boxRestHorses = boxNums
    .filter((n) => !prioritySet.has(n))
    .map((n) => horseMap.get(n))
    .filter((h): h is HorsePrediction => Boolean(h))
    .sort((a, b) => rankScore(b) - rankScore(a) || b.l4_final_win_prob - a.l4_final_win_prob)

  const pickedSet = new Set([...priorityHorses, ...boxRestHorses].map((h) => h.horse_num))
  const remainingSorted = [...race.horses]
    .filter((h) => !pickedSet.has(h.horse_num))
    .sort((a, b) => rankScore(b) - rankScore(a) || b.l4_final_win_prob - a.l4_final_win_prob)

  const top5 = [...priorityHorses, ...boxRestHorses, ...remainingSorted].slice(0, 5)
  const summaryList: HorseMarkEntry[] = []

  top5.forEach((h, idx) => {
    const spec = BOX5_MARKS[idx]
    const entry: HorseMarkEntry = {
      markKey: spec.markKey,
      mark: spec.mark,
      label: spec.label,
      className: spec.className,
      horseNum: h.horse_num,
      horseName: h.horse_name,
      frameNum: h.frame_num,
      order: idx,
      l3BasePlaceProb: h.l3_base_place_prob,
      l4FinalPlaceProb: h.l4_final_place_prob,
      l4FinalWinProb: h.l4_final_win_prob,
    }
    byHorseNum.set(h.horse_num, entry)
    summaryList.push(entry)
  })

  // 2. 展開逆転穴馬（BOX5頭と重複しない馬）へ ☆ を付与
  const upsetNums: number[] = []
  if (Array.isArray(race.upset_candidates) && race.upset_candidates.length > 0) {
    for (const u of race.upset_candidates) {
      upsetNums.push(u.horse_num)
    }
  } else {
    for (const h of race.horses) {
      if (h.upset_flag) upsetNums.push(h.horse_num)
    }
  }

  let upsetOrder = 10
  for (const hn of upsetNums) {
    if (byHorseNum.has(hn)) continue
    const h = horseMap.get(hn)
    if (!h) continue
    const entry: HorseMarkEntry = {
      markKey: 'ana',
      mark: '☆',
      label: '穴',
      className: 'mark-ana',
      horseNum: h.horse_num,
      horseName: h.horse_name,
      frameNum: h.frame_num,
      order: upsetOrder++,
      l3BasePlaceProb: h.l3_base_place_prob,
      l4FinalPlaceProb: h.l4_final_place_prob,
      l4FinalWinProb: h.l4_final_win_prob,
    }
    byHorseNum.set(hn, entry)
    summaryList.push(entry)
  }

  return { byHorseNum, summaryList }
}
