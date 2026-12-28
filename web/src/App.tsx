import React, { useEffect, useState } from 'react'
import { BarChart3, CalendarDays, Eye, TrendingUp, Trophy } from 'lucide-react'
import type {
  BacktestReport,
  PerformanceHistoryDocument,
  PredictionsDocument,
  RaceResultsDocument,
  Win5Document,
} from './types'
import { RaceDashboard } from './pages/RaceDashboard'
import { Win5Dashboard } from './pages/Win5Dashboard'
import { PerformanceDashboard } from './pages/PerformanceDashboard'
import { BacktestAudit } from './pages/BacktestAudit'
import { VisualNotesPanel } from './pages/VisualNotesPanel'

type TabKey = 'races' | 'win5' | 'performance' | 'backtest' | 'visual'

async function safeFetchJson<T>(urls: string[]): Promise<T | null> {
  for (const url of urls) {
    try {
      const res = await fetch(url, { cache: 'no-store' })
      if (res.ok) {
        return (await res.json()) as T
      }
    } catch {
      // try fallback
    }
  }
  return null
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('races')
  const [predictions, setPredictions] = useState<PredictionsDocument | null>(null)
  const [win5, setWin5] = useState<Win5Document | null>(null)
  const [backtest, setBacktest] = useState<BacktestReport | null>(null)
  const [performance, setPerformance] = useState<PerformanceHistoryDocument | null>(null)
  const [raceResults, setRaceResults] = useState<RaceResultsDocument | null>(null)
  const [apiAvailable, setApiAvailable] = useState<boolean>(false)
  const [refreshing, setRefreshing] = useState<boolean>(false)
  const [loading, setLoading] = useState<boolean>(true)

  const loadAll = async () => {
    setLoading(true)
    try {
      const health = await safeFetchJson<{ status: string }>(['/api/health'])
      const isApiOk = Boolean(health?.status === 'ok')
      setApiAvailable(isApiOk)

      const [p, w, b, perf, rr] = await Promise.all([
        safeFetchJson<PredictionsDocument>(isApiOk ? ['/api/predictions', './predictions.json'] : ['./predictions.json', '/api/predictions']),
        safeFetchJson<Win5Document>(isApiOk ? ['/api/win5', './win5.json'] : ['./win5.json', '/api/win5']),
        safeFetchJson<BacktestReport>(isApiOk ? ['/api/backtest', './backtest_report.json'] : ['./backtest_report.json', '/api/backtest']),
        safeFetchJson<PerformanceHistoryDocument>(
          isApiOk ? ['/api/performance', './performance_history.json'] : ['./performance_history.json', '/api/performance'],
        ),
        safeFetchJson<RaceResultsDocument>(
          isApiOk ? ['/api/results', './race_results.json'] : ['./race_results.json', '/api/results'],
        ),
      ])
      setPredictions(p)
      setWin5(w)
      setBacktest(b)
      setPerformance(perf)
      setRaceResults(rr)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadAll()
  }, [])

  const handleRefreshOdds = async () => {
    setRefreshing(true)
    try {
      const res = await fetch('/api/refresh-odds', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          box_ev_threshold: Number(predictions?.ev_policy?.sanrenpuku_box5_ev_threshold ?? 1.1),
          form12_ev_threshold: Number(predictions?.ev_policy?.sanrenpuku_form12_ev_threshold ?? 1.15),
          wide_ev_threshold: Number(predictions?.ev_policy?.wide_ev_threshold ?? 1.2),
          skip_network: false,
        }),
      })
      if (res.ok) {
        await loadAll()
      }
    } finally {
      setRefreshing(false)
    }
  }

  const isTestOracle =
    predictions?.prediction_mode === 'TEST_ORACLE_REPLAY' || predictions?.is_production_prediction === false

  return (
    <div>
      {isTestOracle && (
        <div className="oracle-banner" role="alert">
          TEST ORACLE REPLAY MODE：{predictions?.warning || '確定結果から合成した動作確認専用データです（本番予想ではありません）'}
        </div>
      )}

      <header className="app-header">
        <div className="header-inner">
          <div className="brand">
            <h1>ジェミ予想3</h1>
            <span className="brand-sub">Jemi Yosou Next / 4-Layer Orthogonal Quant</span>
          </div>

          <nav className="nav-tabs" aria-label="メインナビゲーション">
            <button
              id="nav-races"
              className={`nav-tab ${activeTab === 'races' ? 'active' : ''}`}
              onClick={() => setActiveTab('races')}
            >
              <CalendarDays size={15} />
              週末予想
            </button>
            <button
              id="nav-win5"
              className={`nav-tab ${activeTab === 'win5' ? 'active' : ''}`}
              onClick={() => setActiveTab('win5')}
            >
              <Trophy size={15} />
              WIN5専用
            </button>
            <button
              id="nav-performance"
              className={`nav-tab ${activeTab === 'performance' ? 'active' : ''}`}
              onClick={() => setActiveTab('performance')}
            >
              <TrendingUp size={15} />
              的中率・回収率
            </button>
            <button
              id="nav-backtest"
              className={`nav-tab ${activeTab === 'backtest' ? 'active' : ''}`}
              onClick={() => setActiveTab('backtest')}
            >
              <BarChart3 size={15} />
              バックテスト＆SHAP監査
            </button>
            <button
              id="nav-visual"
              className={`nav-tab ${activeTab === 'visual' ? 'active' : ''}`}
              onClick={() => setActiveTab('visual')}
            >
              <Eye size={15} />
              L2映像メモDB
            </button>
          </nav>
        </div>
      </header>

      <main className="main-container">
        {loading ? (
          <div className="panel empty-state">データを読み込み中です...</div>
        ) : (
          <>
            {activeTab === 'races' && (
              <RaceDashboard
                data={predictions}
                performance={performance}
                backtest={backtest}
                raceResults={raceResults}
                onRefreshOdds={handleRefreshOdds}
                refreshing={refreshing}
                apiAvailable={apiAvailable}
              />
            )}
            {activeTab === 'win5' && <Win5Dashboard data={win5} />}
            {activeTab === 'performance' && (
              <PerformanceDashboard history={performance} backtest={backtest} />
            )}
            {activeTab === 'backtest' && <BacktestAudit report={backtest} />}
            {activeTab === 'visual' && <VisualNotesPanel apiAvailable={apiAvailable} />}
          </>
        )}
      </main>
    </div>
  )
}
