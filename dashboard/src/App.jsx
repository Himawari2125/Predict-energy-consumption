
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity,
  ArrowUpRight,
  BarChart3,
  Bell,
  ChevronDown,
  Clock3,
  Cpu,
  Database,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Settings,
  Zap,
} from 'lucide-react'

import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import {
  getHealth,
  getHistory,
  getPrediction,
} from './services/api'

const navigation = [
  { name: 'Dashboard', icon: LayoutDashboard },
  { name: 'Predictions', icon: Activity },
  { name: 'Analytics', icon: BarChart3 },
  { name: 'Model Performance', icon: Cpu },
  { name: 'Dataset Explorer', icon: Database },
]

function formatDate(value) {
  if (!value) return 'Not available'
  return new Date(value).toLocaleString()
}

function Sidebar({ activePage, setActivePage, mobileOpen, setMobileOpen }) {
  return (
    <>
      {mobileOpen && (
        <button
          className="fixed inset-0 z-40 bg-black/60 lg:hidden"
          onClick={() => setMobileOpen(false)}
          aria-label="Close navigation"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-64 flex-col border-r border-white/10 bg-[#0c1424] transition-transform lg:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-20 items-center gap-3 border-b border-white/10 px-6">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-400/15 text-cyan-400">
            <Zap size={23} />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white">
              Energi<span className="text-cyan-400">AI</span>
            </h1>
            <p className="text-[10px] tracking-[2px] text-slate-500">
              ENERGY INTELLIGENCE
            </p>
          </div>
        </div>

        <div className="px-4 pt-8">
          <p className="mb-4 px-3 text-[10px] font-semibold tracking-[2px] text-slate-500">
            WORKSPACE
          </p>

          <nav className="space-y-1">
            {navigation.map(({ name, icon: Icon }) => (
              <button
                key={name}
                onClick={() => {
                  setActivePage(name)
                  setMobileOpen(false)
                }}
                className={`flex w-full items-center gap-3 rounded-xl px-3 py-3 text-sm transition ${
                  activePage === name
                    ? 'bg-cyan-400/10 font-semibold text-cyan-400'
                    : 'text-slate-400 hover:bg-white/5 hover:text-white'
                }`}
              >
                <Icon size={18} />
                {name}
                {name === 'Dashboard' && (
                  <span className="ml-auto h-1.5 w-1.5 rounded-full bg-cyan-400" />
                )}
              </button>
            ))}
          </nav>
        </div>

        <div className="mt-auto p-4">
          <div className="rounded-2xl border border-cyan-400/10 bg-cyan-400/5 p-4">
            <div className="mb-3 flex items-center gap-2 text-cyan-400">
              <Cpu size={17} />
              <span className="text-xs font-semibold">AI ENGINE</span>
            </div>
            <p className="text-xs leading-5 text-slate-400">
              Machine learning powered electricity forecasting.
            </p>
            <div className="mt-3 flex items-center gap-2 text-[11px] text-emerald-400">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              Three models configured
            </div>
          </div>

          <button className="mt-4 flex w-full items-center gap-3 rounded-xl px-3 py-3 text-sm text-slate-400 hover:bg-white/5">
            <Settings size={18} />
            Settings
          </button>
        </div>
      </aside>
    </>
  )
}

function StatCard({ title, value, unit, subtitle, icon: Icon, accent }) {
  return (
    <div className="rounded-2xl border border-white/[0.07] bg-[#111c30] p-5 transition hover:border-cyan-400/20">
      <div className="flex items-center justify-between">
        <p className="text-sm text-slate-400">{title}</p>
        <div className={`rounded-xl p-2 ${accent}`}>
          <Icon size={19} />
        </div>
      </div>

      <div className="mt-5 flex items-baseline gap-2">
        <span className="text-3xl font-bold tracking-tight text-white">
          {value}
        </span>
        <span className="text-sm text-slate-400">{unit}</span>
      </div>

      <p className="mt-2 text-xs text-slate-500">{subtitle}</p>
    </div>
  )
}

function ForecastCard({ title, data, description }) {
  return (
    <div className="rounded-2xl border border-white/[0.07] bg-[#111c30] p-5">
      <div className="flex items-center justify-between">
        <p className="text-sm font-medium text-slate-300">{title}</p>
        <Clock3 size={17} className="text-slate-500" />
      </div>

      <div className="mt-5 flex items-baseline gap-2">
        <span className="text-3xl font-bold text-white">
          {data ? data.prediction_kw.toFixed(3) : '--'}
        </span>
        <span className="text-sm text-slate-400">kW</span>
      </div>

      <p className="mt-2 text-xs text-slate-500">{description}</p>

      <div className="mt-4 border-t border-white/[0.07] pt-3">
        <p className="truncate text-[11px] text-slate-500">
          Model: {data?.model || 'Loading...'}
        </p>
      </div>
    </div>
  )
}

function App() {
  const [activePage, setActivePage] = useState('Dashboard')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [health, setHealth] = useState(null)
  const [history, setHistory] = useState([])
  const [predictions, setPredictions] = useState({})
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadDashboard = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const [healthData, historyData, minute, hour, day] =
        await Promise.all([
          getHealth(),
          getHistory(100),
          getPrediction('1min'),
          getPrediction('1hour'),
          getPrediction('24hours'),
        ])

      setHealth(healthData)
      setHistory(historyData.records || [])
      setPredictions({
        '1min': minute,
        '1hour': hour,
        '24hours': day,
      })
    } catch (err) {
      setError(err.message || 'Unable to connect to the API.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    const timer = setTimeout(() => {
      loadDashboard()
    }, 0)

    return () => clearTimeout(timer)
  }, [loadDashboard])

  const chartData = useMemo(
    () =>
      history.map((record) => ({
        time: new Date(record.datetime).toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
        }),
        consumption: record.consumption_kw,
      })),
    [history],
  )

  const latest = history.length
    ? history[history.length - 1]
    : null

  const average =
    history.length > 0
      ? history.reduce((sum, item) => sum + item.consumption_kw, 0) /
        history.length
      : null

  const modelsReady =
    health && Object.values(health.models_loaded).every(Boolean)

  return (
    <div className="min-h-screen bg-[#080f1d] text-slate-100">
      <Sidebar
        activePage={activePage}
        setActivePage={setActivePage}
        mobileOpen={mobileOpen}
        setMobileOpen={setMobileOpen}
      />

      <main className="min-h-screen lg:pl-64">
        <header className="sticky top-0 z-30 flex h-20 items-center justify-between border-b border-white/[0.07] bg-[#080f1d]/90 px-5 backdrop-blur-xl md:px-8">
          <div className="flex items-center gap-3">
            <button
              className="rounded-lg p-2 text-slate-400 hover:bg-white/5 lg:hidden"
              onClick={() => setMobileOpen(true)}
            >
              <Menu size={21} />
            </button>

            <div>
              <h2 className="text-lg font-semibold text-white">
                {activePage}
              </h2>
              <p className="hidden text-xs text-slate-500 sm:block">
                Energy intelligence and forecasting platform
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="hidden items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-3 py-2 text-xs sm:flex">
              <span
                className={`h-2 w-2 rounded-full ${
                  modelsReady ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
              <span className="text-slate-300">
                {modelsReady ? 'API Connected' : 'Connecting...'}
              </span>
            </div>

            <button
              onClick={loadDashboard}
              disabled={loading}
              className="rounded-xl border border-white/10 p-2.5 text-slate-400 transition hover:bg-white/5 hover:text-white disabled:opacity-50"
              title="Refresh dashboard"
            >
              <RefreshCw
                size={18}
                className={loading ? 'animate-spin' : ''}
              />
            </button>

            <button className="relative rounded-xl border border-white/10 p-2.5 text-slate-400 hover:bg-white/5">
              <Bell size={18} />
              <span className="absolute right-2 top-2 h-1.5 w-1.5 rounded-full bg-cyan-400" />
            </button>

            <div className="hidden items-center gap-2 border-l border-white/10 pl-4 sm:flex">
              <div className="flex h-9 w-9 items-center justify-center rounded-full bg-cyan-400/15 text-sm font-bold text-cyan-400">
                AI
              </div>
              <ChevronDown size={15} className="text-slate-500" />
            </div>
          </div>
        </header>

        <div className="mx-auto max-w-[1600px] space-y-8 p-5 md:p-8">
          <section className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
            <div>
              <p className="mb-2 text-xs font-semibold tracking-[2px] text-cyan-400">
                ENERGY OVERVIEW
              </p>
              <h1 className="text-2xl font-bold tracking-tight text-white md:text-3xl">
                Energy Dashboard
              </h1>
              <p className="mt-2 text-sm text-slate-400">
                Monitor historical consumption and explore AI-powered forecasts.
              </p>
            </div>

            <button
              onClick={loadDashboard}
              className="flex items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 py-2.5 text-sm font-semibold text-[#07111e] transition hover:bg-cyan-300"
            >
              <RefreshCw size={16} />
              Refresh data
            </button>
          </section>

          {error && (
            <div className="rounded-xl border border-red-400/20 bg-red-400/10 p-4 text-sm text-red-300">
              {error} Check that your FastAPI server is running on port 8000.
            </div>
          )}

          <section>
            <div className="mb-4 flex items-center justify-between">
              <h3 className="font-semibold text-white">Consumption overview</h3>
              <span className="text-xs text-slate-500">
                Latest historical records
              </span>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <StatCard
                title="Latest Consumption"
                value={latest ? latest.consumption_kw.toFixed(3) : '--'}
                unit="kW"
                subtitle="Most recent historical reading"
                icon={Zap}
                accent="bg-cyan-400/10 text-cyan-400"
              />

              <StatCard
                title="Average Consumption"
                value={average !== null ? average.toFixed(3) : '--'}
                unit="kW"
                subtitle="Average of displayed records"
                icon={Activity}
                accent="bg-violet-400/10 text-violet-400"
              />

              <StatCard
                title="Next 1 Hour Forecast"
                value={
                  predictions['1hour']
                    ? predictions['1hour'].prediction_kw.toFixed(3)
                    : '--'
                }
                unit="kW"
                subtitle="AI point forecast"
                icon={ArrowUpRight}
                accent="bg-emerald-400/10 text-emerald-400"
              />

              <StatCard
                title="Forecasting Models"
                value={
                  health
                    ? `${Object.values(health.models_loaded).filter(Boolean).length}/3`
                    : '--'
                }
                unit="ready"
                subtitle="Machine learning models loaded"
                icon={Cpu}
                accent="bg-amber-400/10 text-amber-400"
              />
            </div>
          </section>

          <section className="grid gap-6 xl:grid-cols-[1.7fr_1fr]">
            <div className="rounded-2xl border border-white/[0.07] bg-[#111c30] p-5 md:p-6">
              <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="font-semibold text-white">
                    Historical consumption
                  </h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Electricity usage in kilowatts
                  </p>
                </div>
                <div className="flex items-center gap-2 text-xs text-cyan-400">
                  <span className="h-2 w-2 rounded-full bg-cyan-400" />
                  Active power
                </div>
              </div>

              <div className="h-[280px] w-full">
                {chartData.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData}>
                      <defs>
                        <linearGradient id="powerGradient" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#22d3ee" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#22d3ee" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid stroke="#253247" strokeDasharray="4 4" vertical={false} />
                      <XAxis
                        dataKey="time"
                        tick={{ fill: '#64748b', fontSize: 10 }}
                        axisLine={false}
                        tickLine={false}
                        minTickGap={30}
                      />
                      <YAxis
                        tick={{ fill: '#64748b', fontSize: 10 }}
                        axisLine={false}
                        tickLine={false}
                        width={40}
                      />
                      <Tooltip
                        contentStyle={{
                          background: '#0c1424',
                          border: '1px solid #26364d',
                          borderRadius: '12px',
                          color: '#fff',
                        }}
                        formatter={(value) => [`${Number(value).toFixed(3)} kW`, 'Consumption']}
                      />
                      <Area
                        type="monotone"
                        dataKey="consumption"
                        stroke="#22d3ee"
                        strokeWidth={2}
                        fill="url(#powerGradient)"
                        dot={false}
                        activeDot={{ r: 5, fill: '#22d3ee' }}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-full items-center justify-center text-sm text-slate-500">
                    {loading ? 'Loading historical data...' : 'No chart data available'}
                  </div>
                )}
              </div>

              <div className="mt-4 border-t border-white/[0.07] pt-4 text-xs text-slate-500">
                Showing {history.length} latest historical records
              </div>
            </div>

            <div className="rounded-2xl border border-white/[0.07] bg-[#111c30] p-5 md:p-6">
              <div className="mb-6">
                <h3 className="font-semibold text-white">AI Forecasts</h3>
                <p className="mt-1 text-xs text-slate-500">
                  Predictions for three time horizons
                </p>
              </div>

              <div className="space-y-4">
                <ForecastCard
                  title="Next 1 minute"
                  data={predictions['1min']}
                  description="Point forecast at t + 1 minute"
                />
                <ForecastCard
                  title="Next 1 hour"
                  data={predictions['1hour']}
                  description="Point forecast at t + 60 minutes"
                />
                <ForecastCard
                  title="Next 24 hours"
                  data={predictions['24hours']}
                  description="Point forecast at t + 1,440 minutes"
                />
              </div>
            </div>
          </section>

          <section className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-white/[0.07] bg-[#111c30] p-5">
              <div className="flex items-center gap-3">
                <div className="rounded-xl bg-emerald-400/10 p-3 text-emerald-400">
                  <Database size={20} />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    Historical dataset
                  </h3>
                  <p className="text-xs text-slate-500">
                    Individual Household Electric Power Consumption
                  </p>
                </div>
              </div>
              <div className="mt-5 grid grid-cols-2 gap-4">
                <div>
                  <p className="text-xs text-slate-500">Last observation</p>
                  <p className="mt-1 text-sm font-medium text-slate-200">
                    {latest ? formatDate(latest.datetime) : '--'}
                  </p>
                </div>
                <div>
                  <p className="text-xs text-slate-500">Records displayed</p>
                  <p className="mt-1 text-sm font-medium text-slate-200">
                    {history.length}
                  </p>
                </div>
              </div>
            </div>

            <div className="rounded-2xl border border-white/[0.07] bg-[#111c30] p-5">
              <div className="flex items-center gap-3">
                <div className="rounded-xl bg-cyan-400/10 p-3 text-cyan-400">
                  <Cpu size={20} />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    System health
                  </h3>
                  <p className="text-xs text-slate-500">
                    Backend and model availability
                  </p>
                </div>
              </div>

              <div className="mt-5 space-y-3">
                <div className="flex items-center justify-between text-sm">
                  <span className="text-slate-400">FastAPI backend</span>
                  <span className={health?.status === 'healthy' ? 'text-emerald-400' : 'text-amber-400'}>
                    {health?.status || 'Checking'}
                  </span>
                </div>
                {health && Object.entries(health.models_loaded).map(([name, ready]) => (
                  <div key={name} className="flex items-center justify-between text-sm">
                    <span className="text-slate-400">{name} model</span>
                    <span className={ready ? 'text-emerald-400' : 'text-red-400'}>
                      {ready ? 'Ready' : 'Unavailable'}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </section>

          <footer className="border-t border-white/[0.07] py-5 text-center text-xs text-slate-600">
            EnergiAI · AI-powered energy forecasting · Historical dataset demonstration
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
