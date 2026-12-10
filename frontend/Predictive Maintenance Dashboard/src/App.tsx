import { useState } from 'react'
import {
  Activity, AlertTriangle, BarChart3, Bell, BookOpen, BrainCircuit, ChevronRight, CircleGauge,
  Database, FlaskConical, Gauge, GitBranch, HelpCircle, Info, LayoutDashboard, Menu,
  PanelLeftClose, Play, RefreshCw, Search, Server, Settings, SlidersHorizontal, Sparkles,
  Wrench, X,
} from 'lucide-react'
import { datasetId, datasetName, useApi } from './api/context'
import { Badge, Button, Select } from './components/ui'
import {
  AboutPage, AllPredictionsPage, ArchitecturePage, ConnectionPage, DatasetsPage, EquipmentPage,
  FutureFeaturePage, GenericPlannedPage, HelpPage, NotificationsPage, OverviewPage, type PageId,
  PredictionPage, SensorPage,
} from './pages/DynamicPages'

type ViewMode = 'operator' | 'research'

const navigation = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard, mode: 'both' },
  { id: 'datasets', label: 'Dataset Management', icon: Database, mode: 'both' },
  { id: 'equipment', label: 'All Equipment', icon: Gauge, mode: 'both' },
  { id: 'sensors', label: 'Sensor Monitoring', icon: Activity, mode: 'both' },
  { id: 'prediction', label: 'RUL Prediction', icon: CircleGauge, mode: 'operator' },
  { id: 'predictions', label: 'All Predictions', icon: BarChart3, mode: 'operator' },
  { id: 'maintenance', label: 'Maintenance', icon: Wrench, mode: 'operator' },
  { id: 'notifications', label: 'Notifications', icon: Bell, mode: 'operator' },
  { id: 'preprocessing', label: 'Data Preprocessing', icon: SlidersHorizontal, mode: 'research' },
  { id: 'diffusion', label: 'Diffusion Analysis', icon: Sparkles, mode: 'research' },
  { id: 'routing', label: 'Window Routing', icon: GitBranch, mode: 'research' },
  { id: 'performance', label: 'Model Performance', icon: FlaskConical, mode: 'research' },
  { id: 'architecture', label: 'System Architecture', icon: BrainCircuit, mode: 'both' },
  { id: 'help', label: 'Help & Glossary', icon: BookOpen, mode: 'both' },
  { id: 'connection', label: 'Connection Settings', icon: Server, mode: 'both' },
  { id: 'about', label: 'About Project', icon: Info, mode: 'both' },
] as const

const pageTitles: Record<PageId, [string, string]> = {
  overview: ['Fleet intelligence', 'Actual equipment information returned by the connected backend.'],
  datasets: ['Dataset management', 'Browse backend datasets, validate files and inspect records.'],
  equipment: ['All equipment', 'Search and inspect every unit returned for the selected dataset split.'],
  sensors: ['Sensor monitoring', 'Explore actual sensor history and backend-calculated statistics.'],
  prediction: ['Remaining Useful Life', 'Run predictions only when a compatible trained model is available.'],
  predictions: ['All predictions', 'Review predicted RUL values currently available from the backend.'],
  maintenance: ['Maintenance information', 'Backend-derived priorities and decision-support recommendations.'],
  notifications: ['Notification centre', 'Backend processing and equipment updates.'],
  preprocessing: ['Data preprocessing', 'Backend-provided transformations and model-ready data.'],
  diffusion: ['Diffusion analysis', 'Actual trained-model denoising and generation outputs.'],
  routing: ['Window routing', 'Backend-provided temporal branches and window assignments.'],
  performance: ['Model performance', 'Actual evaluation metrics returned by the backend.'],
  architecture: ['System architecture', 'Project and capability metadata from the backend.'],
  help: ['Help centre', 'Plain-language guidance and technical definitions.'],
  connection: ['Connection settings', 'Configure and verify the FastAPI backend connection.'],
  about: ['About the project', 'Live project metadata and integration scope.'],
}

function Landing({ onStart }: { onStart: (page: PageId) => void }) {
  const { connectionStatus } = useApi()
  return <div className="min-h-screen bg-[#f7f8f8] text-slate-800">
    <header className="mx-auto flex h-20 max-w-7xl items-center px-5 sm:px-8"><div className="flex items-center gap-3"><span className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#153d5d]"><Activity className="h-5 w-5 text-teal-300" /></span><div><p className="font-display text-base font-extrabold">PrognosAI</p><p className="text-[9px] font-bold uppercase tracking-[.16em] text-slate-400">Industrial intelligence</p></div></div><div className="ml-auto flex items-center gap-2"><Badge tone={connectionStatus === 'connected' ? 'green' : connectionStatus === 'connecting' ? 'amber' : 'red'}>{connectionStatus}</Badge><Button variant="secondary" onClick={() => onStart('overview')}>Open application</Button></div></header>
    <main className="mx-auto grid min-h-[680px] max-w-7xl items-center gap-12 px-5 py-14 sm:px-8 lg:grid-cols-[1.1fr_.9fr]"><div><Badge>FastAPI-connected research interface</Badge><h1 className="mt-6 max-w-3xl font-display text-4xl font-extrabold leading-[1.13] tracking-[-.035em] text-[#102f49] sm:text-5xl">Predictive Maintenance of Industrial Equipment using Hybrid Architecture (Diffusion and TFT)</h1><p className="mt-6 max-w-2xl text-base leading-8 text-slate-500">This platform analyses equipment sensor readings to estimate when a machine might require maintenance, helping prevent unexpected failures.</p><p className="mt-3 max-w-2xl text-sm leading-7 text-slate-400">No sample records or model outputs are generated by the frontend. Unavailable features remain clearly disabled until the evolving backend supports them.</p><div className="mt-8 flex flex-wrap gap-3"><Button onClick={() => onStart(connectionStatus === 'connected' ? 'datasets' : 'connection')}>{connectionStatus === 'connected' ? 'Choose a dataset' : 'Connect backend'} <ChevronRight className="h-4 w-4" /></Button><Button variant="secondary" onClick={() => onStart('help')}><HelpCircle className="h-4 w-4" />How it works</Button></div></div><div className="relative"><div className="absolute -inset-5 rounded-[32px] bg-[#e8f1f1]" /><div className="relative rounded-[28px] border border-white bg-white p-6 shadow-[0_20px_60px_rgba(20,60,82,.13)]"><div className="flex items-center justify-between"><p className="text-sm font-bold">Integration readiness</p><Badge tone={connectionStatus === 'connected' ? 'green' : 'grey'}>{connectionStatus === 'connected' ? 'Backend online' : 'Awaiting backend'}</Badge></div><div className="mt-6 space-y-3">{[['Datasets','Loaded dynamically from FastAPI'],['Equipment','Split-aware backend records'],['Sensors','Actual history and statistics'],['Models','Enabled only when available']].map(([title,text],index) => <div key={title} className="flex items-center gap-3 rounded-xl bg-slate-50 p-4"><span className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-50 text-xs font-bold text-teal-700">0{index+1}</span><div><p className="text-xs font-bold">{title}</p><p className="text-[11px] text-slate-400">{text}</p></div></div>)}</div></div></div></main>
  </div>
}

function App() {
  const [page, setPage] = useState<PageId>('overview')
  const [showLanding, setShowLanding] = useState(true)
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [mode, setMode] = useState<ViewMode>('operator')
  const {
    datasets, selectedDatasetId, setSelectedDatasetId, split, setSplit, connectionStatus,
    health, refreshAll, } = useApi()

  const goTo = (target: PageId) => {
    setPage(target)
    setShowLanding(false)
    setMobileOpen(false)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }
  const visibleNavigation = navigation.filter((item) => item.mode === 'both' || item.mode === mode)
  const renderPage = () => ({
    overview: <OverviewPage goTo={goTo} />,
    datasets: <DatasetsPage goTo={goTo} />,
    equipment: <EquipmentPage goTo={goTo} />,
    sensors: <SensorPage />,
    prediction: <PredictionPage />,
    predictions: <AllPredictionsPage />,
    maintenance: <GenericPlannedPage type="maintenance" />,
    notifications: <NotificationsPage />,
    preprocessing: <FutureFeaturePage kind="preprocessing" title="Data preprocessing" explanation="Raw records are cleaned, selected, scaled and grouped into sequences for model use." />,
    diffusion: <FutureFeaturePage kind="diffusion" title="Diffusion model" explanation="When trained, the model can reduce unwanted noise and generate additional sensor sequences." />,
    routing: <FutureFeaturePage kind="routing" title="Intelligent window routing" explanation="The system analyses sensor behaviour and determines which amount of historical information is appropriate for prediction." />,
    performance: <GenericPlannedPage type="performance" />,
    architecture: <ArchitecturePage />,
    help: <HelpPage goTo={goTo} />,
    connection: <ConnectionPage />,
    about: <AboutPage />,
  }[page])

  if (showLanding) return <Landing onStart={goTo} />
  return <div className="min-h-screen bg-[#f4f7f9]">
    {mobileOpen && <button aria-label="Close navigation" onClick={() => setMobileOpen(false)} className="fixed inset-0 z-40 bg-slate-950/30 backdrop-blur-sm lg:hidden" />}
    <aside className={`fixed inset-y-0 left-0 z-50 flex flex-col border-r border-slate-200 bg-white transition-all duration-300 ${collapsed ? 'lg:w-[78px]' : 'lg:w-[252px]'} ${mobileOpen ? 'w-[280px] translate-x-0' : 'w-[280px] -translate-x-full lg:translate-x-0'}`}>
      <div className="flex h-[76px] items-center gap-3 border-b border-slate-100 px-5"><button onClick={() => setShowLanding(true)} className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#153d5d]"><Activity className="h-5 w-5 text-teal-300" /></button>{!collapsed && <div><p className="font-display text-sm font-extrabold">PrognosAI</p><p className="text-[9px] font-bold uppercase tracking-wider text-slate-400">Industrial intelligence</p></div>}<button onClick={() => setMobileOpen(false)} className="ml-auto lg:hidden"><X className="h-5 w-5" /></button></div>
      {!collapsed && <div className="mx-3 mt-4 flex rounded-xl bg-slate-100 p-1"><button onClick={() => setMode('operator')} className={`flex-1 rounded-lg px-2 py-2 text-[11px] font-bold ${mode === 'operator' ? 'bg-white text-slate-800 shadow-sm' : 'text-slate-500'}`}>Operator</button><button onClick={() => setMode('research')} className={`flex-1 rounded-lg px-2 py-2 text-[11px] font-bold ${mode === 'research' ? 'bg-white text-slate-800 shadow-sm' : 'text-slate-500'}`}>Research</button></div>}
      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4 scrollbar-thin">{visibleNavigation.map((item) => <button title={collapsed ? item.label : undefined} key={item.id} onClick={() => goTo(item.id)} className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-[13px] font-semibold transition ${page === item.id ? 'bg-[#eaf5f4] text-teal-800' : 'text-slate-500 hover:bg-slate-50 hover:text-slate-800'} ${collapsed ? 'lg:justify-center' : ''}`}><item.icon className={`h-[18px] w-[18px] shrink-0 ${page === item.id ? 'text-teal-700' : 'text-slate-400'}`} />{!collapsed && <span>{item.label}</span>}</button>)}</nav>
      <div className="border-t border-slate-100 p-3">{!collapsed && <button onClick={() => goTo('connection')} className="w-full rounded-xl bg-slate-50 p-3 text-left"><div className="flex items-center gap-2"><span className={`h-2 w-2 rounded-full ${connectionStatus === 'connected' ? 'bg-emerald-500' : connectionStatus === 'connecting' ? 'bg-amber-500' : 'bg-red-500'}`} /><p className="text-xs font-bold capitalize">{connectionStatus}</p></div><p className="mt-1 text-[10px] text-slate-400">{health?.api_version ? `API ${health.api_version}` : 'Open connection settings'}</p></button>}<button onClick={() => setCollapsed(!collapsed)} className="mt-2 hidden w-full items-center justify-center rounded-lg py-2 text-slate-400 hover:bg-slate-50 lg:flex">{collapsed ? <ChevronRight className="h-4 w-4" /> : <><PanelLeftClose className="mr-2 h-4 w-4" /><span className="text-xs font-semibold">Collapse sidebar</span></>}</button></div>
    </aside>
    <div className={`transition-all duration-300 ${collapsed ? 'lg:pl-[78px]' : 'lg:pl-[252px]'}`}>
      <header className="sticky top-0 z-30 flex min-h-[76px] items-center border-b border-slate-200/80 bg-white/90 px-4 py-3 backdrop-blur-xl sm:px-7"><button onClick={() => setMobileOpen(true)} className="mr-3 rounded-lg p-2 text-slate-500 lg:hidden"><Menu className="h-5 w-5" /></button><div className="min-w-0"><h1 className="truncate font-display text-lg font-bold sm:text-xl">{pageTitles[page][0]}</h1></div><div className="ml-auto flex items-center gap-2">{!['about','architecture','help','connection'].includes(page) && (<Select className="hidden w-52 md:block" value={selectedDatasetId} onChange={(event) => setSelectedDatasetId(event.target.value)} disabled={!datasets.length}><option value="">Select dataset…</option>{datasets.map((dataset) => <option key={datasetId(dataset)} value={datasetId(dataset)}>{datasetName(dataset)}</option>)}</Select>)}{!['about','architecture','help','connection','predictions','prediction','maintenance','notifications','performance','diffusion','routing'].includes(page) && (<Select className="hidden w-28 xl:block" value={split} onChange={(event) => setSplit(event.target.value as 'train' | 'test')}><option value="train">Training</option><option value="test">Testing</option></Select>)}<button onClick={refreshAll} title="Refresh data" className="rounded-xl border border-slate-200 p-2 text-slate-400 hover:text-slate-700"><RefreshCw className="h-4 w-4" /></button><button onClick={() => goTo('help')} title="Help" className="rounded-xl border border-slate-200 p-2 text-slate-400 hover:text-slate-700"><HelpCircle className="h-4 w-4" /></button><button onClick={() => goTo('connection')} title="Connection settings" className="rounded-xl border border-slate-200 p-2 text-slate-400 hover:text-slate-700"><Server className="h-4 w-4" /></button></div></header>
      <main className="page-enter mx-auto max-w-[1600px] p-4 sm:p-7" key={page}>{renderPage()}</main>
      
    </div>
  </div>
}

export default App
