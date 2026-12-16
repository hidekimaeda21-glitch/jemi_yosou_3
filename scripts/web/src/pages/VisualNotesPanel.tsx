import React, { useEffect, useState } from 'react'
import { Eye, Plus, Trash2 } from 'lucide-react'
import type { VisualTargetConditions } from '../types'

interface VisualEntry {
  index: number
  horse_id: string
  horse_name: string
  note_date: string
  trouble_score: number
  wide_loss_score: number
  spare_energy_score: number
  bias_against_score: number
  negative_flag_score: number
  memo: string
  target_conditions?: VisualTargetConditions
  current_decay_weight: number
}

interface Props {
  apiAvailable: boolean
}

function splitCsv(val: string): string[] {
  return val
    .split(/[,、\s]+/)
    .map((s) => s.trim())
    .filter(Boolean)
}

function summarizeConditions(cond?: VisualTargetConditions): string[] {
  if (!cond) return []
  const pills: string[] = []
  if (cond.venues?.length) pills.push(`場:${cond.venues.join('/')}`)
  if (cond.surfaces?.length) {
    pills.push(cond.surfaces.map((s) => (s === 'turf' ? '芝' : s === 'dirt' ? 'ダート' : s)).join('/'))
  }
  if (cond.distance_min || cond.distance_max) {
    pills.push(`距離:${cond.distance_min ?? ''}〜${cond.distance_max ?? ''}m`)
  }
  if (cond.track_conditions?.length) pills.push(`馬場:${cond.track_conditions.join('/')}`)
  if (cond.expected_pace) pills.push(`展開:${cond.expected_pace}`)
  if (cond.tags?.length) pills.push(...cond.tags)
  return pills
}

export const VisualNotesPanel: React.FC<Props> = ({ apiAvailable }) => {
  const [entries, setEntries] = useState<VisualEntry[]>([])
  const [refDate, setRefDate] = useState<string>('')
  const [saving, setSaving] = useState(false)
  const [form, setForm] = useState({
    horse_id: '',
    horse_name: '',
    note_date: new Date().toISOString().slice(0, 10),
    trouble_score: 0,
    wide_loss_score: 0,
    spare_energy_score: 0,
    bias_against_score: 0,
    negative_flag_score: 0,
    memo: '',
    venuesText: '',
    surfaceChoice: '',
    distanceMin: '',
    distanceMax: '',
    trackConditionsText: '',
    expectedPace: '',
    tagsText: '',
  })

  const loadNotes = async () => {
    if (!apiAvailable) return
    try {
      const res = await fetch('/api/visual-notes')
      if (res.ok) {
        const json = await res.json()
        setEntries(json.entries || [])
        setRefDate(json.reference_date || '')
      }
    } catch {
      // ignore in static mode
    }
  }

  useEffect(() => {
    loadNotes()
  }, [apiAvailable])

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!apiAvailable || !form.horse_id.trim()) return
    setSaving(true)
    try {
      const payload = {
        horse_id: form.horse_id.trim(),
        horse_name: form.horse_name.trim(),
        note_date: form.note_date,
        trouble_score: form.trouble_score,
        wide_loss_score: form.wide_loss_score,
        spare_energy_score: form.spare_energy_score,
        bias_against_score: form.bias_against_score,
        negative_flag_score: form.negative_flag_score,
        memo: form.memo.trim(),
        target_conditions: {
          venues: splitCsv(form.venuesText),
          surfaces: form.surfaceChoice ? [form.surfaceChoice] : [],
          distance_min: form.distanceMin ? Number(form.distanceMin) : null,
          distance_max: form.distanceMax ? Number(form.distanceMax) : null,
          track_conditions: splitCsv(form.trackConditionsText),
          expected_pace: form.expectedPace || null,
          tags: splitCsv(form.tagsText),
        },
      }
      const res = await fetch('/api/visual-notes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      if (res.ok) {
        setForm({
          ...form,
          horse_id: '',
          horse_name: '',
          memo: '',
          venuesText: '',
          surfaceChoice: '',
          distanceMin: '',
          distanceMax: '',
          trackConditionsText: '',
          expectedPace: '',
          tagsText: '',
        })
        await loadNotes()
      }
    } finally {
      setSaving(false)
    }
  }

  const handleDelete = async (idx: number) => {
    if (!apiAvailable) return
    await fetch(`/api/visual-notes/${idx}`, { method: 'DELETE' })
    await loadNotes()
  }

  return (
    <div>
      <section className="panel">
        <div className="panel-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Eye size={18} color="var(--accent-turf)" />
            <h2 className="panel-title">Layer 2：人間による映像定性DB（data/horse_features.json）</h2>
          </div>
          <span className="section-sub">
            タイムディケイ厳守：60日以内 100% / 61〜90日 50% / 91日以降 0%（狙い目条件一致時は特注馬として自動連携）
          </span>
        </div>

        {!apiAvailable ? (
          <div style={{ padding: 14, background: 'var(--bg-subtle)', borderRadius: 8, fontSize: 13 }}>
            現在は静的閲覧モードです。ブラウザから <code>data/horse_features.json</code> を編集するには、ローカルで{' '}
            <code className="mono">jemi serve</code> を起動してアクセスしてください。
          </div>
        ) : (
          <form onSubmit={handleSubmit}>
            <div className="form-grid">
              <div className="field">
                <label>netkeiba 馬ID (10桁)</label>
                <input
                  required
                  placeholder="例: 2022105081"
                  value={form.horse_id}
                  onChange={(e) => setForm({ ...form, horse_id: e.target.value })}
                />
              </div>
              <div className="field">
                <label>馬名</label>
                <input
                  placeholder="例: ミュージアムマイル"
                  value={form.horse_name}
                  onChange={(e) => setForm({ ...form, horse_name: e.target.value })}
                />
              </div>
              <div className="field">
                <label>対象レース日 (YYYY-MM-DD)</label>
                <input
                  type="date"
                  required
                  value={form.note_date}
                  onChange={(e) => setForm({ ...form, note_date: e.target.value })}
                />
              </div>
              <div className="field">
                <label>前走不利 (0〜3)</label>
                <input
                  type="number"
                  step="0.5"
                  min={0}
                  max={3}
                  value={form.trouble_score}
                  onChange={(e) => setForm({ ...form, trouble_score: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>外回しロス (0〜3)</label>
                <input
                  type="number"
                  step="0.5"
                  min={0}
                  max={3}
                  value={form.wide_loss_score}
                  onChange={(e) => setForm({ ...form, wide_loss_score: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>余力残し (0〜3)</label>
                <input
                  type="number"
                  step="0.5"
                  min={0}
                  max={3}
                  value={form.spare_energy_score}
                  onChange={(e) => setForm({ ...form, spare_energy_score: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>バイアス逆行 (0〜3)</label>
                <input
                  type="number"
                  step="0.5"
                  min={0}
                  max={3}
                  value={form.bias_against_score}
                  onChange={(e) => setForm({ ...form, bias_against_score: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>減点材料 (0〜3)</label>
                <input
                  type="number"
                  step="0.5"
                  min={0}
                  max={3}
                  value={form.negative_flag_score}
                  onChange={(e) => setForm({ ...form, negative_flag_score: Number(e.target.value) })}
                />
              </div>
              <div className="field" style={{ gridColumn: '1 / -1' }}>
                <label>映像メモ（レース内容・不利状況）</label>
                <input
                  placeholder="例: 4角大外ブン回しで0.2秒差、直線余力十分"
                  value={form.memo}
                  onChange={(e) => setForm({ ...form, memo: e.target.value })}
                />
              </div>
            </div>

            <div className="form-subsection">
              <div className="form-subsection-title">
                狙い目条件タグ（任意：条件一致時に「L2映像メモ一致」特注馬として自動ブースト＆穴枠ピックアップ）
              </div>
              <div className="form-grid" style={{ marginBottom: 0 }}>
                <div className="field">
                  <label>狙い競馬場（カンマ区切り）</label>
                  <input
                    placeholder="例: 東京,阪神"
                    value={form.venuesText}
                    onChange={(e) => setForm({ ...form, venuesText: e.target.value })}
                  />
                </div>
                <div className="field">
                  <label>コース（芝/ダート）</label>
                  <select
                    value={form.surfaceChoice}
                    onChange={(e) => setForm({ ...form, surfaceChoice: e.target.value })}
                  >
                    <option value="">指定なし</option>
                    <option value="turf">芝</option>
                    <option value="dirt">ダート</option>
                  </select>
                </div>
                <div className="field">
                  <label>距離 最小 (m)</label>
                  <input
                    type="number"
                    step="100"
                    placeholder="例: 1600"
                    value={form.distanceMin}
                    onChange={(e) => setForm({ ...form, distanceMin: e.target.value })}
                  />
                </div>
                <div className="field">
                  <label>距離 最大 (m)</label>
                  <input
                    type="number"
                    step="100"
                    placeholder="例: 2000"
                    value={form.distanceMax}
                    onChange={(e) => setForm({ ...form, distanceMax: e.target.value })}
                  />
                </div>
                <div className="field">
                  <label>馬場状態（カンマ区切り）</label>
                  <input
                    placeholder="例: 稍重,重,不良"
                    value={form.trackConditionsText}
                    onChange={(e) => setForm({ ...form, trackConditionsText: e.target.value })}
                  />
                </div>
                <div className="field">
                  <label>狙い展開</label>
                  <select
                    value={form.expectedPace}
                    onChange={(e) => setForm({ ...form, expectedPace: e.target.value })}
                  >
                    <option value="">指定なし</option>
                    <option value="HIGH">HIGH（ハイペース差し向け）</option>
                    <option value="SLOW">SLOW（スロー前残り向け）</option>
                  </select>
                </div>
                <div className="field" style={{ gridColumn: '1 / -1' }}>
                  <label>自由タグ（カンマ区切り）</label>
                  <input
                    placeholder="例: 直線長い,外差し,距離短縮狙い"
                    value={form.tagsText}
                    onChange={(e) => setForm({ ...form, tagsText: e.target.value })}
                  />
                </div>
              </div>
            </div>

            <button type="submit" className="action-btn primary" disabled={saving}>
              <Plus size={14} />
              {saving ? '保存中...' : '映像メモを登録'}
            </button>
          </form>
        )}
      </section>

      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">登録済み映像メモ一覧 ({entries.length}件)</h3>
          {refDate && <span className="section-sub mono">基準日: {refDate}</span>}
        </div>
        {entries.length === 0 ? (
          <div className="empty-state">登録済みの映像定性メモはありません。</div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>レース日</th>
                  <th>馬名 / ID</th>
                  <th className="num-right">残存ディケイ</th>
                  <th className="num-right">不利/外/余力/逆/減</th>
                  <th>狙い目条件タグ</th>
                  <th>メモ</th>
                  {apiAvailable && <th>操作</th>}
                </tr>
              </thead>
              <tbody>
                {entries.map((item) => {
                  const condPills = summarizeConditions(item.target_conditions)
                  return (
                    <tr key={`${item.horse_id}-${item.note_date}-${item.index}`}>
                      <td className="mono">{item.note_date}</td>
                      <td>
                        <div style={{ fontWeight: 700 }}>{item.horse_name || '-'}</div>
                        <div className="mono section-sub">{item.horse_id}</div>
                      </td>
                      <td className="num-right">
                        <span
                          className={`badge ${
                            item.current_decay_weight >= 1
                              ? 'badge-buy'
                              : item.current_decay_weight > 0
                                ? 'badge-visual'
                                : 'badge-skip'
                          }`}
                        >
                          {Math.round(item.current_decay_weight * 100)}%
                        </span>
                      </td>
                      <td className="num-right mono">
                        {item.trouble_score}/{item.wide_loss_score}/{item.spare_energy_score}/{item.bias_against_score}/
                        {item.negative_flag_score}
                      </td>
                      <td className="wrap-cell">
                        {condPills.length > 0 ? (
                          <div className="badge-group">
                            {condPills.map((p) => (
                              <span key={p} className="badge badge-l2match">
                                {p}
                              </span>
                            ))}
                          </div>
                        ) : (
                          <span className="section-sub">-</span>
                        )}
                      </td>
                      <td className="wrap-cell">{item.memo}</td>
                      {apiAvailable && (
                        <td>
                          <button className="action-btn" onClick={() => handleDelete(item.index)}>
                            <Trash2 size={13} />
                          </button>
                        </td>
                      )}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}
