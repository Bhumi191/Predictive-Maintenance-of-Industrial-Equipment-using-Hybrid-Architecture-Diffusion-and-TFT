
import { SensorLearningDiagrams } from "../components/SensorLearningDiagrams"
import { EnginePicker } from '../components/EnginePicker'
import { SensorReference, sensorLabel, sensorTip, labeledReadings } from "../components/SensorReference"
import { FleetPage, FleetOverviewNotice, fetchFleetEngines, withFleetHealth } from '../components/operator/FleetPanels'
import { TFTResearchPage } from '../components/tft/TFTResearchPage'
import { DualWindowPredictionPage } from '../components/tft/DualWindowPredictionPage'
import { useEffect, useMemo, useRef, useState } from 'react'
import DatasetUpload from '../components/DatasetUpload'
import {
  Activity, AlertTriangle, ArrowRight, BarChart3, CheckCircle2, ChevronLeft, ChevronRight,
  CircleGauge, Database, Download, ExternalLink, FileText, Gauge, GitBranch, Grid2X2, Info,
  List, Microscope, RefreshCw, Search, Server, Settings, ShieldCheck, SlidersHorizontal,
  Sparkles, Upload, Wifi, WifiOff, Wrench, X,
} from 'lucide-react'
import {
  CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { ApiError } from '../api/client'
import { datasetId, datasetName, useApi } from '../api/context'
import { plannedEndpoints } from '../api/endpoints'
import type {
  DatasetInfo, DatasetPreviewResponse, EngineDetails, EngineSummary, EnginesResponse,
  SensorReadingsResponse, UnknownRecord, ValidationResponse,
} from '../api/types'
import { useResource } from '../hooks/useResource'
import ResearchResults from '../components/ResearchResults'
import InteractiveResearch from '../components/InteractiveResearch'
import {
  Badge, Button, Card, DynamicFields, EmptyState, ErrorState, InfoTip, LoadingState, SectionTitle, Select,
} from '../components/ui'

export type PageId =
  | 'overview' | 'datasets' | 'equipment' | 'preprocessing' | 'sensors' | 'diffusion' | 'routing'
  | 'prediction' | 'predictions' | 'performance' | 'maintenance' | 'notifications' | 'architecture'
  | 'help' | 'about' | 'connection'

const tooltipStyle = { borderRadius: 10, border: '1px solid #dce5eb', boxShadow: '0 8px 28px #19364d18', fontSize: 12 }

function idOfEngine(engine?: EngineSummary) {
  return String(engine?.engine_id ?? engine?.unique_id ?? '')
}

function nameOfEngine(engine?: EngineSummary) {
  return String(engine?.engine_name ?? (idOfEngine(engine) ? `Equipment ${idOfEngine(engine)}` : 'Unnamed equipment'))
}

function statusTone(status?: string | null): 'green' | 'amber' | 'red' | 'grey' {
  const value = status?.toLowerCase() ?? ''
  if (value.includes('critical') || value.includes('fail')) return 'red'
  if (value.includes('attention') || value.includes('maintenance') || value.includes('warning')) return 'amber'
  if (value.includes('healthy') || value.includes('normal')) return 'green'
  return 'grey'
}

function formatValue(value: unknown, suffix = '') {
  if (value === undefined || value === null || value === '') return 'Not available'
  return `${String(value)}${suffix}`
}

function downloadJson(filename: string, value: unknown) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }))
  link.download = filename
  link.click()
  URL.revokeObjectURL(link.href)
}

function useEngines() {
  const { api, selectedDatasetId, split, refreshVersion } = useApi()
  return useResource<EnginesResponse>(
    (signal) => fetchFleetEngines(api, selectedDatasetId, split, signal),
    [api, selectedDatasetId, split, refreshVersion],
    Boolean(selectedDatasetId),
  )
}

function PageNotice({ children }: { children: React.ReactNode }) {
  return <div className="rounded-2xl border border-blue-200 bg-blue-50 p-4 text-xs leading-5 text-blue-900"><div className="flex gap-2"><Info className="mt-0.5 h-4 w-4 shrink-0" /><div>{children}</div></div></div>
}

export function OverviewPage({ goTo }: { goTo: (page: PageId) => void }) {
  const { datasets, selectedDatasetId, split, connectionStatus, lastConnectedAt } = useApi()
  const enginesResource = useEngines()
  const selected = datasets.find((item) => datasetId(item) === selectedDatasetId)
  const engines = enginesResource.data?.engines ?? []
  const counts = useMemo(() => engines.reduce<Record<'green' | 'amber' | 'red' | 'grey', number>>((result, engine) => {
    const tone = statusTone(engine.health_status)
    result[tone] += 1
    return result
  }, { green: 0, amber: 0, red: 0, grey: 0 }), [engines])
  const predicted = engines.filter((engine) => typeof engine.predicted_rul === 'number')
  const average = predicted.length ? predicted.reduce((sum, engine) => sum + Number(engine.predicted_rul), 0) / predicted.length : null
  const lowest = [...predicted].sort((a, b) => Number(a.predicted_rul) - Number(b.predicted_rul))[0]
  const metricCards = [
    ['Equipment units', enginesResource.data?.total_engines ?? engines.length, 'Records returned for the selected split', Gauge, 'equipment'],
    ['Healthy', counts.green, 'Backend health status', ShieldCheck, 'equipment'],
    ['Attention required', counts.amber, 'Backend health status', Wrench, 'maintenance'],
    ['Critical', counts.red, 'Backend health status', AlertTriangle, 'maintenance'],
    ['Average predicted RUL', average === null ? 'Not available' : `${average.toFixed(1)} cycles`, `${predicted.length} predictions available`, CircleGauge, 'predictions'],
  ] as const
  return <div className="space-y-5">
    {connectionStatus !== 'connected' && <ErrorState message="Connect to the FastAPI backend to load datasets, equipment and predictions." onRetry={() => goTo('connection')} />}
    <Card className="p-5"><div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between"><div><Badge tone="blue">Actual backend data</Badge><h2 className="mt-3 font-display text-xl font-bold text-slate-900">{selected ? datasetName(selected) : 'No dataset selected'}</h2><p className="mt-1 text-xs text-slate-500">Dashboard values refresh from the selected dataset and split. Missing predictions remain unavailable.</p></div><div className="text-left sm:text-right"><p className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Last synchronised</p><p className="mt-1 text-xs font-semibold text-slate-600">{lastConnectedAt?.toLocaleString() ?? 'Never'}</p></div></div></Card>
    {!enginesResource.loading && !enginesResource.error && <FleetOverviewNotice data={enginesResource.data?.dataset_id === selectedDatasetId && enginesResource.data?.split === split ? enginesResource.data : null} onMaintenance={()=>goTo('maintenance')} onNotifications={()=>goTo('notifications')} />}
    {enginesResource.loading ? <LoadingState label="Loading equipment summary…" rows={5} /> : enginesResource.error ? <ErrorState message={enginesResource.error.message} status={enginesResource.error.status} onRetry={enginesResource.refresh} /> :
      <><div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">{metricCards.map(([label, value, detail, Icon, target]) => <button key={label} onClick={() => goTo(target)} className="rounded-2xl border border-slate-200/80 bg-white p-5 text-left shadow-sm transition hover:-translate-y-0.5 hover:shadow-md"><Icon className="h-5 w-5 text-teal-700" /><p className="mt-4 text-xs font-semibold text-slate-500">{label}</p><p className="mt-1 font-display text-2xl font-bold text-slate-900">{value}</p><p className="mt-1 text-[11px] text-slate-400">{detail}</p></button>)}</div>
      <div className="grid gap-5 lg:grid-cols-[1.2fr_.8fr]"><Card className="p-5"><SectionTitle title="Equipment health status" subtitle="Classifications returned by the backend; unevaluated equipment is kept separate." /><div className="grid gap-3 sm:grid-cols-4">{[['Healthy',counts.green,'green'],['Attention',counts.amber,'amber'],['Critical',counts.red,'red'],['Not evaluated',counts.grey,'grey']].map(([label,value,tone]) => <div key={label} className="rounded-xl bg-slate-50 p-4"><Badge tone={tone as 'green' | 'amber' | 'red' | 'grey'}>{label}</Badge><p className="mt-3 text-2xl font-bold text-slate-800">{value}</p></div>)}</div>{!engines.length && <div className="mt-4"><EmptyState title="No equipment returned" message="The selected dataset split contains no equipment records." /></div>}</Card><Card className="p-5"><SectionTitle title="Lowest available RUL" subtitle="Ground-truth RUL is never substituted for a prediction." />{lowest ? <div><p className="text-sm font-bold text-slate-800">{nameOfEngine(lowest)}</p><p className="mt-2 font-display text-4xl font-extrabold text-slate-900">{lowest.predicted_rul} <span className="text-sm text-slate-400">cycles</span></p><Badge tone={statusTone(lowest.health_status)}>{lowest.health_status ?? 'Status unavailable'}</Badge><button onClick={() => goTo('equipment')} className="mt-5 block text-xs font-bold text-teal-700">Open equipment explorer <ArrowRight className="inline h-3.5 w-3.5" /></button></div> : <EmptyState title="No predictions available" message="The backend has not returned predicted RUL values for this split." />}</Card></div></>}
  </div>
}

function DatasetCard({ dataset, selected, onSelect }: { dataset: DatasetInfo; selected: boolean; onSelect: () => void }) {
  const { split } = useApi()
  const splitKey = split === 'train' ? 'training' : 'testing'
  const legacyKey = split === 'train' ? 'training_info' : 'testing_info'
  const rawStats = Object.prototype.hasOwnProperty.call(dataset, splitKey)
    ? dataset[splitKey]
    : dataset[legacyKey]
  const stats = rawStats && typeof rawStats === 'object' && !Array.isArray(rawStats)
    ? rawStats as Record<string, unknown>
    : undefined
  const hasSplitStats = Object.prototype.hasOwnProperty.call(dataset, splitKey) || Object.prototype.hasOwnProperty.call(dataset, legacyKey)
  const stat = (key: 'total_records' | 'total_engines' | 'total_columns' | 'total_sensors') =>
    hasSplitStats ? stats?.[key] : dataset[key]
  const splitError = dataset[`${splitKey}_error`]
  const metrics = [
    ['Records', stat('total_records')],
    ['Equipment', stat('total_engines')],
    ['Columns', stat('total_columns')],
    ['Sensors', stat('total_sensors')],
  ] as const
  const known = new Set(['dataset_id','id','dataset_name','name','description','equipment_type','training_info','testing_info','total_records','total_engines','total_columns','total_sensors','sensor_names','processed_data_available','actual_rul_file_available','source','source_url'])
  const additional = Object.fromEntries(Object.entries(dataset).filter(([key]) => !known.has(key)))
  const source = String(dataset.source_url ?? dataset.source ?? '')
  return <Card className={`flex flex-col p-5 ${selected ? 'border-teal-500 ring-2 ring-teal-100' : ''}`}><div className="flex items-start justify-between"><Database className="h-5 w-5 text-teal-700" />{selected && <Badge>Selected</Badge>}</div><h3 className="mt-4 text-sm font-bold text-slate-800">{datasetName(dataset)}</h3><p className="mt-1 text-xs text-slate-500">{formatValue(dataset.equipment_type, ' · equipment type')}</p><p className="mt-1 text-[10px] font-semibold text-slate-500">{split === 'train' ? 'Training split' : 'Testing split'}</p>{dataset.description && <p className="mt-3 text-xs leading-5 text-slate-500">{String(dataset.description)}</p>}<div className="mt-4 grid grid-cols-2 gap-2">{metrics.map(([label,value]) => <div key={label} className="rounded-lg bg-slate-50 p-2"><p className="text-[10px] text-slate-400">{label}</p><p className="mt-1 text-xs font-bold text-slate-700">{formatValue(value)}</p></div>)}</div>{typeof splitError === 'string' && <p className="mt-3 text-xs text-amber-700" role="status">The backend could not load statistics for this split.</p>}<div className="mt-4 flex flex-wrap gap-2"><Button onClick={onSelect}>{selected ? 'Selected' : 'Select dataset'}</Button>{source && <a href={source} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 px-2 text-xs font-bold text-teal-700">Source <ExternalLink className="h-3 w-3" /></a>}</div>{Object.keys(additional).length > 0 && <details className="mt-4"><summary className="cursor-pointer text-xs font-semibold text-slate-500">Additional backend fields</summary><div className="mt-3"><DynamicFields value={additional} /></div></details>}</Card>
}

export function DatasetsPage({ goTo }: { goTo: (page: PageId) => void }) {
  const { api, datasets, datasetsLoading, datasetsError, refreshDatasets, selectedDatasetId, setSelectedDatasetId, split, setSplit } = useApi()
  const [search, setSearch] = useState('')
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(10)
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null)
  const [previewLoading, setPreviewLoading] = useState(false)
  const [previewError, setPreviewError] = useState<ApiError | null>(null)
  const [fileType, setFileType] = useState<'train' | 'test' | 'rul'>('train')
  const [file, setFile] = useState<File | null>(null)
  const [validation, setValidation] = useState<ValidationResponse | null>(null)
  const [validationError, setValidationError] = useState<ApiError | null>(null)
  const [validating, setValidating] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)
  const filtered = datasets.filter((dataset) => datasetName(dataset).toLowerCase().includes(search.toLowerCase()))

  const loadPreview = async () => {
    if (!selectedDatasetId) return
    const controller = new AbortController()
    setPreviewLoading(true); setPreviewError(null)
    try { setPreview(await api.getDatasetPreview({ datasetId: selectedDatasetId, split, page, pageSize, signal: controller.signal })) }
    catch (error) { setPreview(null); setPreviewError(error instanceof ApiError ? error : new ApiError('Preview could not be loaded.')) }
    finally { setPreviewLoading(false) }
  }
  useEffect(() => { loadPreview() }, [api, selectedDatasetId, split, page, pageSize])

  const validate = async () => {
    if (!file) return
    setValidating(true); setValidation(null); setValidationError(null)
    try { setValidation(await api.validateDataset(file, fileType)) }
    catch (error) { setValidationError(error instanceof ApiError ? error : new ApiError('File validation failed.')) }
    finally { setValidating(false) }
  }
  const columns = preview?.selected_columns?.length ? preview.selected_columns : preview?.available_columns ?? Object.keys(preview?.records?.[0] ?? {})
  return <div className="space-y-5">
    <Card className="p-5"><DatasetUpload /><SectionTitle title="Available datasets" subtitle="Loaded directly from GET /api/v1/datasets. Newly returned compatible datasets appear automatically." action={<Button variant="secondary" onClick={refreshDatasets}><RefreshCw className="h-4 w-4" />Refresh list</Button>} /><div className="relative mb-4"><Search className="absolute left-3 top-3 h-4 w-4 text-slate-400" /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search available datasets…" className="h-10 w-full rounded-xl border border-slate-200 pl-9 pr-3 text-sm" /></div>{datasetsLoading ? <LoadingState /> : datasetsError ? <ErrorState message={datasetsError} onRetry={refreshDatasets} /> : filtered.length ? <div className="grid gap-4 lg:grid-cols-2 xl:grid-cols-3">{filtered.map((dataset) => <DatasetCard key={datasetId(dataset)} dataset={dataset} selected={selectedDatasetId === datasetId(dataset)} onSelect={() => { setSelectedDatasetId(datasetId(dataset)); setPage(1) }} />)}</div> : <EmptyState title="No datasets available" message="The backend returned no dataset entries. Add datasets to the backend and refresh this list." />}</Card>
    <div className="grid gap-5 lg:grid-cols-[.8fr_1.2fr]"><Card className="p-5"><SectionTitle title="Validate a C-MAPSS file" subtitle="POST /api/v1/datasets/validate checks the file but does not save it." /><Select value={fileType} onChange={(event) => setFileType(event.target.value as 'train' | 'test' | 'rul')}><option value="train">Training data</option><option value="test">Testing data</option><option value="rul">Ground-truth RUL labels</option></Select><input ref={fileRef} type="file" accept=".txt,text/plain" className="hidden" onChange={(event) => { setFile(event.target.files?.[0] ?? null); setValidation(null); setValidationError(null) }} /><button onClick={() => fileRef.current?.click()} onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); setFile(event.dataTransfer.files[0] ?? null) }} className="mt-3 flex w-full flex-col items-center rounded-xl border-2 border-dashed border-slate-200 bg-slate-50 p-6"><Upload className="h-5 w-5 text-teal-700" /><p className="mt-2 text-sm font-semibold text-slate-700">{file?.name ?? 'Drop a TXT file or browse'}</p><p className="mt-1 text-[11px] text-slate-400">Current backend capability: C-MAPSS TXT, maximum 20 MB</p></button>{file && <div className="mt-3 flex items-center justify-between rounded-xl bg-slate-50 p-3"><p className="text-xs text-slate-600">{(file.size / 1024 / 1024).toFixed(2)} MB</p><div className="flex gap-2"><button onClick={() => fileRef.current?.click()} className="text-xs font-bold text-teal-700">Replace</button><button onClick={() => {setFile(null);setValidation(null)}} className="text-xs font-bold text-red-600">Remove</button></div></div>}<div className="mt-4"><Button disabled={!file || validating} onClick={validate}>{validating ? <RefreshCw className="h-4 w-4 animate-spin" /> : <CheckCircle2 className="h-4 w-4" />}{validating ? 'Validating…' : 'Validate file'}</Button></div>{validation && <div className={`mt-4 rounded-xl p-4 ${validation.valid ?? validation.is_valid ? 'bg-emerald-50 text-emerald-800' : 'bg-amber-50 text-amber-900'}`}><p className="text-sm font-bold">{validation.valid ?? validation.is_valid ? 'Validation successful' : 'The file needs attention'}</p><p className="mt-1 text-xs">{validation.message ?? 'Review the validation fields below.'}</p><details className="mt-3"><summary className="cursor-pointer text-xs font-bold">Validation details</summary><div className="mt-3"><DynamicFields value={validation} exclude={['valid','is_valid','message']} /></div></details></div>}{validationError && <div className="mt-4"><ErrorState message={validationError.message} status={validationError.status} onRetry={validate} /></div>}<PageNotice>Permanent TXT dataset upload is available through
      the Add New Dataset section. Custom CSV mapping
      is not supported yet.</PageNotice></Card>
      <Card className="p-5"><SectionTitle title="Dataset preview" subtitle="Actual paginated records from GET /api/v1/datasets/preview" action={<div className="flex gap-2"><Select value={split} onChange={(event) => {setSplit(event.target.value as 'train' | 'test');setPage(1)}}><option value="train">Training split</option><option value="test">Testing split</option></Select><Button variant="secondary" onClick={loadPreview}><RefreshCw className="h-4 w-4" /></Button></div>} />{previewLoading ? <LoadingState /> : previewError ? <ErrorState message={previewError.message} status={previewError.status} onRetry={loadPreview} /> : preview?.records?.length ? <><div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4">{[['Original records',preview.original_records],['Filtered records',preview.filtered_records],['Columns',preview.total_columns],['Available engines',preview.available_engines?.length]].map(([key,value]) => <div key={key} className="rounded-xl bg-slate-50 p-3"><p className="text-[10px] text-slate-400">{key}</p><p className="mt-1 text-sm font-bold">{formatValue(value)}</p></div>)}</div><div className="overflow-x-auto"><table className="w-full min-w-[700px] text-left text-xs"><thead><tr className="bg-slate-50">{columns.map((column) => <th key={column} className="px-3 py-3 font-semibold text-slate-500">{column}</th>)}</tr></thead><tbody>{preview.records.map((record,index) => <tr key={index} className="border-t border-slate-100">{columns.map((column) => <td key={column} className="max-w-48 truncate px-3 py-3 text-slate-600">{formatValue(record[column])}</td>)}</tr>)}</tbody></table></div><div className="mt-4 flex items-center justify-between"><div className="flex items-center gap-2"><Select value={pageSize} onChange={(event) => {setPageSize(Number(event.target.value));setPage(1)}}><option value="10">10 rows</option><option value="25">25 rows</option><option value="50">50 rows</option><option value="100">100 rows</option></Select><Button variant="ghost" onClick={() => downloadJson(`${selectedDatasetId}-preview.json`, preview.records)}><Download className="h-4 w-4" />Download</Button></div><div className="flex items-center gap-2"><span className="text-xs text-slate-400">Page {preview.page ?? page} of {preview.total_pages ?? 1}</span><button disabled={!preview.has_previous} onClick={() => setPage(value => Math.max(1,value-1))} className="rounded-lg border p-2 disabled:opacity-30"><ChevronLeft className="h-4 w-4" /></button><button disabled={!preview.has_next} onClick={() => setPage(value => value+1)} className="rounded-lg border p-2 disabled:opacity-30"><ChevronRight className="h-4 w-4" /></button></div></div></> : <EmptyState title="No preview records" message="Choose a dataset and split. The backend may not have records for this selection." />}</Card></div>
    <div className="flex justify-end"><Button onClick={() => goTo('equipment')}>Continue to equipment <ArrowRight className="h-4 w-4" /></Button></div>
  </div>
}

function EquipmentPageWithOriginalContent({ goTo }: { goTo: (page: PageId) => void }) {
  const { api, selectedDatasetId, split, setSplit, selectedEngineId, setSelectedEngineId } = useApi()
  const resource = useEngines()
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('all')
  const [sort, setSort] = useState('id')
  const [view, setView] = useState<'table' | 'grid'>('table')
  const [page, setPage] = useState(1)
  const [selected, setSelected] = useState<string[]>([])
  const pageSize = 20
  const engines = useMemo(() => (resource.data?.engines ?? []).filter((engine) => {
    const matchesText = `${idOfEngine(engine)} ${nameOfEngine(engine)}`.toLowerCase().includes(query.toLowerCase())
    return matchesText && (status === 'all' || (engine.health_status ?? 'not evaluated').toLowerCase() === status)
  }).sort((a,b) => sort === 'rul' ? (a.predicted_rul ?? Number.POSITIVE_INFINITY) - (b.predicted_rul ?? Number.POSITIVE_INFINITY) : sort === 'cycles' ? Number(b.latest_cycle ?? b.total_records ?? 0) - Number(a.latest_cycle ?? a.total_records ?? 0) : idOfEngine(a).localeCompare(idOfEngine(b),undefined,{numeric:true})), [resource.data, query, status, sort])
  const visible = engines.slice((page-1)*pageSize,page*pageSize)
  const details = useResource<EngineDetails>((signal) => api.getEngine(selectedEngineId,selectedDatasetId,split,signal),[api,selectedEngineId,selectedDatasetId,split],Boolean(selectedEngineId))
  const toggle = (id:string) => setSelected(current => current.includes(id) ? current.filter(item => item !== id) : [...current,id])
  if (selectedEngineId) return <EngineDetailsView details={withFleetHealth(details.data, resource.data, selectedDatasetId, split)} loading={details.loading} error={details.error} onRetry={details.refresh} onBack={() => setSelectedEngineId('')} onNavigate={(direction) => {
    const index = engines.findIndex(engine => idOfEngine(engine) === selectedEngineId)
    const next = engines[index + direction]
    if (next) setSelectedEngineId(idOfEngine(next))
  }} canPrevious={engines.findIndex(engine => idOfEngine(engine) === selectedEngineId) > 0} canNext={engines.findIndex(engine => idOfEngine(engine) === selectedEngineId) < engines.length-1} goTo={goTo} />
  return <div className="space-y-5">
    {split === 'train' && <Card className="flex flex-wrap items-center justify-between gap-3 p-4"><p className="text-sm text-slate-600">Training records are historical runs. Health estimates are available for evaluated test equipment.</p><Button variant="secondary" onClick={()=>{setSelectedEngineId('');setSelected([]);setPage(1);setStatus('all');setSplit('test')}}>View evaluated test equipment</Button></Card>}
    <Card className="p-4"><div className="flex flex-col gap-3 xl:flex-row"><div className="relative flex-1"><Search className="absolute left-3 top-3 h-4 w-4 text-slate-400" /><input value={query} onChange={(event) => {setQuery(event.target.value);setPage(1)}} placeholder="Search returned equipment…" className="h-10 w-full rounded-xl border border-slate-200 pl-9 pr-3 text-sm" /></div><Select value={split} onChange={(event) => {setSplit(event.target.value as 'train'|'test');setSelected([]);setPage(1)}}><option value="train">Training split</option><option value="test">Testing split</option></Select><Select value={status} onChange={(event) => {setStatus(event.target.value);setPage(1)}}><option value="all">All health states</option>{Array.from(new Set((resource.data?.engines ?? []).map(engine => engine.health_status).filter(Boolean))).map(value => <option key={value!} value={String(value).toLowerCase()}>{value}</option>)}</Select><Select value={sort} onChange={(event) => setSort(event.target.value)}><option value="id">Sort by ID</option><option value="rul">Lowest predicted RUL</option><option value="cycles">Latest cycle</option></Select><Button variant="secondary" onClick={() => {setQuery('');setStatus('all');setSort('id')}}>Reset</Button><div className="flex rounded-xl bg-slate-100 p-1"><button onClick={() => setView('grid')} className={`rounded-lg p-2 ${view==='grid'?'bg-white shadow-sm':''}`}><Grid2X2 className="h-4 w-4" /></button><button onClick={() => setView('table')} className={`rounded-lg p-2 ${view==='table'?'bg-white shadow-sm':''}`}><List className="h-4 w-4" /></button></div></div></Card>
    {resource.loading ? <LoadingState label="Loading all equipment…" rows={8} /> : resource.error ? <ErrorState message={resource.error.message} status={resource.error.status} onRetry={resource.refresh} /> : !engines.length ? <EmptyState title="No equipment returned" message="The backend returned no equipment for this dataset, split and filter combination." /> : <><div className="flex items-center justify-between"><p className="text-xs text-slate-500">{engines.length} equipment units returned</p><div className="flex items-center gap-3"><label className="text-xs font-semibold text-slate-600"><input type="checkbox" className="mr-2 accent-teal-700" checked={visible.length>0 && visible.every(engine => selected.includes(idOfEngine(engine)))} onChange={() => setSelected(visible.every(engine => selected.includes(idOfEngine(engine))) ? selected.filter(id => !visible.some(engine => idOfEngine(engine)===id)) : Array.from(new Set([...selected,...visible.map(idOfEngine)])))} />Select page</label>{selected.length>0 && <Badge>{selected.length} selected</Badge>}</div></div>{view === 'grid' ? <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">{visible.map(engine => <Card key={idOfEngine(engine)} className="p-5"><div className="flex items-start justify-between"><label className="text-xs text-slate-500"><input type="checkbox" checked={selected.includes(idOfEngine(engine))} onChange={() => toggle(idOfEngine(engine))} className="mr-2 accent-teal-700" />Compare</label><Badge tone={statusTone(engine.health_status)}>{engine.health_status ?? 'Not evaluated'}</Badge></div><h3 className="mt-4 text-sm font-bold">{nameOfEngine(engine)}</h3><p className="mt-1 text-[11px] text-slate-400">ID {idOfEngine(engine)} · {split}</p><div className="mt-4 grid grid-cols-2 gap-2"><DataCell label="Latest cycle" value={engine.latest_cycle} /><DataCell label="Predicted RUL" value={engine.predicted_rul} suffix={engine.predicted_rul == null ? '' : ' cycles'} /></div><Button variant="secondary" onClick={() => setSelectedEngineId(idOfEngine(engine))}>View details</Button></Card>)}</div> : <Card className="overflow-hidden"><div className="overflow-x-auto"><table className="w-full min-w-[850px] text-left text-xs"><thead><tr className="bg-slate-50 text-slate-500">{['Compare','Equipment','Unique ID','Records','First cycle','Latest cycle','Predicted RUL','Health',''].map(label => <th key={label} className="px-4 py-3 font-semibold">{label}</th>)}</tr></thead><tbody>{visible.map(engine => <tr key={idOfEngine(engine)} className="border-t border-slate-100 hover:bg-slate-50"><td className="px-4 py-3"><input type="checkbox" checked={selected.includes(idOfEngine(engine))} onChange={() => toggle(idOfEngine(engine))} className="accent-teal-700" /></td><td className="px-4 py-3 font-bold">{nameOfEngine(engine)}</td><td className="px-4 py-3 text-slate-500">{formatValue(engine.unique_id)}</td><td className="px-4 py-3">{formatValue(engine.total_records)}</td><td className="px-4 py-3">{formatValue(engine.first_cycle)}</td><td className="px-4 py-3">{formatValue(engine.latest_cycle)}</td><td className="px-4 py-3 font-semibold">{engine.predicted_rul == null ? 'Not available' : `${engine.predicted_rul} cycles`}</td><td className="px-4 py-3"><Badge tone={statusTone(engine.health_status)}>{engine.health_status ?? 'Not evaluated'}</Badge></td><td className="px-4 py-3"><button onClick={() => setSelectedEngineId(idOfEngine(engine))} className="font-bold text-teal-700">View</button></td></tr>)}</tbody></table></div></Card>}<Pagination page={page} totalPages={Math.max(1,Math.ceil(engines.length/pageSize))} setPage={setPage} /></>}
  </div>
}

function DataCell({ label, value, suffix = '' }: { label: string; value: unknown; suffix?: string }) {
  return <div className="mb-4 rounded-xl bg-slate-50 p-3"><p className="text-[10px] text-slate-400">{label}</p><p className="mt-1 text-xs font-bold text-slate-700">{formatValue(value,suffix)}</p></div>
}

function Pagination({ page, totalPages, setPage }: { page: number; totalPages: number; setPage: (page:number)=>void }) {
  return <div className="flex items-center justify-between"><p className="text-xs text-slate-400">Page {page} of {totalPages}</p><div className="flex gap-2"><button disabled={page<=1} onClick={() => setPage(page-1)} className="rounded-lg border p-2 disabled:opacity-30"><ChevronLeft className="h-4 w-4" /></button><button disabled={page>=totalPages} onClick={() => setPage(page+1)} className="rounded-lg border p-2 disabled:opacity-30"><ChevronRight className="h-4 w-4" /></button></div></div>
}

function EngineDetailsView({ details, loading, error, onRetry, onBack, onNavigate, canPrevious, canNext, goTo }: { details: EngineDetails | null; loading:boolean; error:ApiError|null; onRetry:()=>void; onBack:()=>void; onNavigate:(direction:number)=>void; canPrevious:boolean; canNext:boolean; goTo:(page:PageId)=>void }) {
  if (loading) return <LoadingState label="Loading equipment details…" rows={7} />
  if (error) return <ErrorState message={error.message} status={error.status} onRetry={onRetry} />
  if (!details) return <EmptyState title="Equipment details unavailable" message="The backend did not return an equipment record." />
  const history = details.complete_sensor_history ?? details.sensor_history
  return <div className="space-y-5"><div className="flex items-center gap-2 text-xs"><button onClick={onBack} className="font-bold text-teal-700">All equipment</button><ChevronRight className="h-3 w-3 text-slate-300" /><span className="text-slate-500">{nameOfEngine(details)}</span></div><Card className="p-5"><div className="flex flex-col gap-5 lg:flex-row lg:items-center"><div><Badge tone={statusTone(details.health_status)}>{details.health_status ?? 'Not evaluated'}</Badge><h2 className="mt-3 font-display text-xl font-bold">{nameOfEngine(details)}</h2><p className="mt-1 text-xs text-slate-400">{details.dataset_id} · {details.split} · ID {idOfEngine(details)}</p></div><div className="grid flex-1 grid-cols-2 gap-2 sm:grid-cols-4 lg:ml-8"><DataCell label="Recorded cycles" value={details.recorded_operating_cycles ?? details.total_records} /><DataCell label="Latest cycle" value={details.latest_cycle} /><DataCell label="Actual RUL" value={details.actual_rul} suffix={details.actual_rul==null?'':' cycles'} /><DataCell label="Predicted RUL" value={details.predicted_rul} suffix={details.predicted_rul==null?'':' cycles'} /></div><div className="flex gap-2"><button disabled={!canPrevious} onClick={() => onNavigate(-1)} className="rounded-lg border p-2 disabled:opacity-30"><ChevronLeft className="h-4 w-4" /></button><button disabled={!canNext} onClick={() => onNavigate(1)} className="rounded-lg border p-2 disabled:opacity-30"><ChevronRight className="h-4 w-4" /></button></div></div></Card><div className="flex gap-2 overflow-x-auto">{[['Overview','equipment'],['Sensor Readings','sensors'],['Preprocessing','preprocessing'],['Diffusion Analysis','diffusion'],['Window Routing','routing'],['RUL Prediction','prediction'],['Maintenance Information','maintenance']].map(([label,page]) => <button key={label} onClick={() => page !== 'equipment' && goTo(page as PageId)} className={`whitespace-nowrap rounded-xl px-4 py-2 text-xs font-semibold ${page==='equipment'?'bg-[#153d5d] text-white':'border bg-white text-slate-600'}`}>{label}</button>)}</div><div className="grid gap-5 lg:grid-cols-2"><Card className="p-5"><SectionTitle title="Latest sensor readings" />{details.latest_sensor_readings && Object.keys(details.latest_sensor_readings).length ? <DynamicFields value={labeledReadings(details.latest_sensor_readings, details.dataset_id)} /> : <EmptyState title="No latest readings" message="The backend did not return latest sensor values." />}</Card><Card className="p-5"><SectionTitle title="Operating settings" />{details.operating_settings && Object.keys(details.operating_settings).length ? <DynamicFields value={details.operating_settings} /> : <EmptyState title="No operating settings" message="No operating settings were returned for this equipment." />}</Card></div><Card className="p-5"><SectionTitle title="Available backend fields" subtitle="Additional compatible fields appear automatically." /><DynamicFields value={details} exclude={['latest_sensor_readings','operating_settings','sensor_history','complete_sensor_history']} />{history ? <details className="mt-4"><summary className="cursor-pointer text-xs font-bold text-slate-600">Raw sensor history metadata</summary><pre className="mt-3 max-h-64 overflow-auto rounded-xl bg-slate-950 p-4 text-[10px] text-slate-200">{JSON.stringify(history,null,2)}</pre></details> : null}</Card></div>
}

function SensorPageWithOriginalContent() {
  const { api, selectedDatasetId, split, selectedEngineId, setSelectedEngineId } = useApi()
  const enginesResource = useEngines()
  const engines = enginesResource.data?.engines ?? []
  const engineDetails = useResource<EngineDetails>((signal) => api.getEngine(selectedEngineId,selectedDatasetId,split,signal),[api,selectedEngineId,selectedDatasetId,split],Boolean(selectedEngineId))
  const sensors = engineDetails.data?.sensor_names ?? []
  const [selectedSensors, setSelectedSensors] = useState<string[]>([])
  const [startCycle, setStartCycle] = useState('')
  const [endCycle, setEndCycle] = useState('')
  useEffect(() => setSelectedSensors([]),[selectedEngineId,selectedDatasetId,split])
  const readings = useResource<SensorReadingsResponse>((signal) => api.getSensorReadings({ datasetId:selectedDatasetId,engineId:selectedEngineId,split,sensors:selectedSensors.length?selectedSensors:['all'],startCycle:startCycle?Number(startCycle):undefined,endCycle:endCycle?Number(endCycle):undefined,signal }),[api,selectedDatasetId,selectedEngineId,split,selectedSensors.join(','),startCycle,endCycle],Boolean(selectedEngineId))
  const records = readings.data?.readings ?? readings.data?.sensor_readings ?? readings.data?.records ?? []
  const availableSensors = readings.data?.available_sensors ?? sensors
  const plottedSensors = readings.data?.selected_sensors ?? (selectedSensors.length ? selectedSensors : availableSensors)
  const cycleKey = records.length ? Object.keys(records[0]).find(key => /cycle|time/i.test(key)) ?? Object.keys(records[0])[0] : 'cycle'
  const toggleSensor = (sensor:string) => setSelectedSensors(current => current.includes(sensor)?current.filter(item=>item!==sensor):[...current,sensor])
  return <div className="space-y-5"><Card className="p-4"><div className="grid gap-3 md:grid-cols-2 xl:grid-cols-5"><EnginePicker options={engines.map(engine => ({ value: idOfEngine(engine), label: nameOfEngine(engine) }))} value={selectedEngineId} onChange={setSelectedEngineId} /><input type="number" value={startCycle} onChange={(event)=>setStartCycle(event.target.value)} placeholder="Start cycle (optional)" className="h-10 rounded-xl border border-slate-200 px-3 text-sm" /><input type="number" value={endCycle} onChange={(event)=>setEndCycle(event.target.value)} placeholder="End cycle (optional)" className="h-10 rounded-xl border border-slate-200 px-3 text-sm" /><Button variant="secondary" onClick={() => {setStartCycle('');setEndCycle('')}}>Reset range</Button><Button variant="secondary" disabled={!readings.data} onClick={() => readings.data && downloadJson(`${selectedDatasetId}-${selectedEngineId}-sensors.json`,readings.data)}><Download className="h-4 w-4" />Download readings</Button></div></Card>{enginesResource.error && <ErrorState message={enginesResource.error.message} status={enginesResource.error.status} onRetry={enginesResource.refresh} />}{!selectedEngineId ? <EmptyState title="Select equipment" message="Choose equipment from the backend-provided list to load its available sensors." /> : engineDetails.loading ? <LoadingState label="Loading available sensors…" /> : engineDetails.error ? <ErrorState message={engineDetails.error.message} status={engineDetails.error.status} onRetry={engineDetails.refresh} /> : <><Card className="p-5"><SectionTitle title="Sensor selection" subtitle="Sensor names come from the selected equipment record." action={<div className="flex gap-2"><Button variant="ghost" onClick={() => setSelectedSensors(availableSensors)}>Select all</Button><Button variant="ghost" onClick={() => setSelectedSensors([])}>Clear selection</Button></div>} />{availableSensors.length ? <div className="flex flex-wrap gap-2">{availableSensors.map(sensor => <button key={sensor} title={sensorTip(sensor,selectedDatasetId)} onClick={() => toggleSensor(sensor)} className={`rounded-lg border px-3 py-2 text-xs font-semibold ${selectedSensors.includes(sensor)||!selectedSensors.length?'border-teal-300 bg-teal-50 text-teal-800':'border-slate-200 text-slate-500'}`}>{sensorLabel(sensor,selectedDatasetId)}</button>)}</div> : <EmptyState title="No sensor names available" message="The engine details response did not include sensor_names." />}</Card>{readings.loading ? <LoadingState label="Loading sensor history…" rows={5} /> : readings.error ? <ErrorState message={readings.error.message} status={readings.error.status} onRetry={readings.refresh} /> : records.length ? <><Card className="p-5"><SectionTitle title="Sensor readings" subtitle={`Actual backend records · ${readings.data?.start_cycle ?? 'first'} to ${readings.data?.end_cycle ?? 'latest'} cycle`} /><div className="h-[380px]"><ResponsiveContainer><LineChart data={records}><CartesianGrid stroke="#edf1f4" vertical={false} /><XAxis dataKey={cycleKey} tick={{fontSize:10}} /><YAxis tick={{fontSize:10}} /><Tooltip contentStyle={tooltipStyle} /><Legend />{plottedSensors.map((sensor,index)=><Line key={sensor} dataKey={sensor} name={sensorLabel(sensor,selectedDatasetId)} type="monotone" dot={false} stroke={['#0b8f87','#173f5f','#e4a11b','#dc5c5c','#7c6bc4'][index%5]} strokeWidth={2} />)}</LineChart></ResponsiveContainer></div><p className="mt-3 text-xs text-slate-400">Use a narrower cycle range to zoom. Separate sensor scales should be compared individually when their ranges differ substantially.</p></Card><Card className="p-5"><SectionTitle title="Statistics returned by backend" /><DynamicFields value={readings.data ?? {}} exclude={['readings','records','sensor_readings','available_sensors','selected_sensors']} /></Card></> : <EmptyState title="No sensor readings returned" message="The backend returned no readings for this equipment, sensor and cycle range." />}</>}</div>
}

function FutureFeaturePageWithOriginalContent({
  kind,
  title,
  explanation
}: {
  kind: 'preprocessing' | 'diffusion' | 'routing'
  title: string
  explanation: string
}) {

  const {
    api,
    baseUrl,
    selectedDatasetId,
    refreshVersion
  } = useApi()

  const path = plannedEndpoints[kind]

  const configPath =
    kind === 'preprocessing'
      ? plannedEndpoints.preprocessingConfig
      : kind === 'diffusion'
        ? plannedEndpoints.diffusionConfig
        : plannedEndpoints.routingConfig

  // Fetch actual results whenever dataset selection changes.
  const output = useResource<UnknownRecord>(
    signal => api.getOptional<UnknownRecord>(
      `${path}?dataset_id=${encodeURIComponent(selectedDatasetId)}`,
      signal
    ),
    [api, path, selectedDatasetId, refreshVersion],
    Boolean(selectedDatasetId)
  )

  // Fetch optional technical configuration.
  const config = useResource<UnknownRecord>(
    signal => api.getOptional<UnknownRecord>(
      `${configPath}?dataset_id=${encodeURIComponent(selectedDatasetId)}`,
      signal
    ),
    [api, configPath, selectedDatasetId, refreshVersion],
    Boolean(selectedDatasetId)
  )

  return (
    <div className="space-y-5">

      <PageNotice>
        <strong>{title} in simple terms:</strong>
        {' '}{explanation}
        {' '}All numerical results are retrieved from the backend.
      </PageNotice>

      {!selectedDatasetId ? (

        <EmptyState
          title="Select a dataset"
          message="Choose a dataset to view its research results."
        />

      ) : output.loading ? (

        <LoadingState
          label={`Loading ${title.toLowerCase()}…`}
        />

      ) : output.error?.status === 404 ? (

        <EmptyState
          title="Feature under development"
          message="This research API is not available yet."
        />

      ) : output.error ? (

        <ErrorState
          message={output.error.message}
          status={output.error.status}
          onRetry={output.refresh}
        />

      ) : !output.data ? (

        <EmptyState
          title="No results available"
          message="The backend has not returned research results."
        />

      ) : output.data.dataset_id !== selectedDatasetId ? (

        <LoadingState label="Loading selected dataset…" />

      ) : output.data.available === false ? (

        <EmptyState
          title="Results not available"
          message={String(
            output.data.message ??
            'This dataset has not completed this ML stage.'
          )}
        />

      ) : (

        <>

          <Card className="p-5">

            <SectionTitle
              title={`${title} results`}
              subtitle={`Actual experimental results · ${selectedDatasetId}`}
              action={
                <Button
                  variant="secondary"
                  onClick={() => downloadJson(
                    `${selectedDatasetId}-${kind}.json`,
                    output.data
                  )}
                >
                  <Download className="h-4 w-4" />
                  Export results
                </Button>
              }
            />

            {/* Interactive sensor graphs and individual routing explanations. */}
            {(kind === 'diffusion' || kind === 'routing') && (
              <div className="mb-6">
                <InteractiveResearch
                  key={`${selectedDatasetId}-${kind}`}
                  kind={kind}
                />
              </div>
            )}

            {/* Existing summary cards, saved graphs and explanations. */}
            <ResearchResults
              value={output.data}
              baseUrl={baseUrl}
            />

          </Card>

          {!output.data.configuration &&
            !config.loading &&
            config.data &&
            config.data.available !== false &&
            (
              <Card className="p-5">

                <SectionTitle
                  title="Technical configuration"
                  subtitle="Actual configuration returned by the backend"
                />

                <ResearchResults
                  value={{ configuration: config.data }}
                  baseUrl={baseUrl}
                />

              </Card>
            )}

        </>

      )}

    </div>
  )
}

function DynamicResult({ value }: { value: UnknownRecord }) {
  const primitives = Object.fromEntries(Object.entries(value).filter(([,item]) => typeof item !== 'object' || item === null))
  const complex = Object.entries(value).filter(([,item]) => typeof item === 'object' && item !== null)
  return <div className="space-y-4"><DynamicFields value={primitives} />{complex.map(([key,item]) => <details key={key} className="rounded-xl border border-slate-200 p-4"><summary className="cursor-pointer text-sm font-bold capitalize text-slate-700">{key.replace(/_/g,' ')}</summary><pre className="mt-3 max-h-80 overflow-auto rounded-xl bg-slate-950 p-4 text-[10px] text-slate-200">{JSON.stringify(item,null,2)}</pre></details>)}</div>
}

export function PredictionPage() {
  return <DualWindowPredictionPage />
}

function usePlannedResource(path:string) {
  const { api, selectedDatasetId, refreshVersion } = useApi()
  return useResource<UnknownRecord>((signal)=>api.getOptional<UnknownRecord>(selectedDatasetId?`${path}?dataset_id=${encodeURIComponent(selectedDatasetId)}`:path,signal),[api,path,selectedDatasetId,refreshVersion],true)
}

export function AllPredictionsPage() {
  const { api, selectedDatasetId, refreshVersion } = useApi()
  const resource = useResource<EnginesResponse>(
    signal => fetchFleetEngines(api, selectedDatasetId, 'test', signal),
    [api, selectedDatasetId, refreshVersion], Boolean(selectedDatasetId),
  )
  const [query,setQuery] = useState('')
  const engines = (resource.data?.dataset_id === selectedDatasetId && resource.data?.split === 'test' ? resource.data.engines ?? [] : []).filter(engine => engine.predicted_rul !== null && engine.predicted_rul !== undefined && `${idOfEngine(engine)} ${nameOfEngine(engine)}`.toLowerCase().includes(query.toLowerCase()))
  return <div className="space-y-5"><p className="text-sm text-slate-500">Evaluated test equipment · Remaining useful life in operating cycles</p><Card className="p-4"><div className="flex gap-3"><div className="relative flex-1"><Search className="absolute left-3 top-3 h-4 w-4 text-slate-400" /><input value={query} onChange={event=>setQuery(event.target.value)} placeholder="Search predictions…" className="h-10 w-full rounded-xl border pl-9 pr-3 text-sm" /></div><Button variant="secondary" disabled={!engines.length} onClick={()=>downloadJson('predictions.json',engines)}><Download className="h-4 w-4" />Export</Button></div></Card>{resource.loading?<LoadingState/>:resource.error?<ErrorState message={resource.error.message} status={resource.error.status} onRetry={resource.refresh}/>:engines.length?<Card className="overflow-hidden"><div className="overflow-x-auto"><table className="w-full min-w-[700px] text-left text-xs"><thead><tr className="bg-slate-50">{['Equipment','Unique ID','Cycles','Predicted RUL','Health status'].map(label=><th key={label} className="px-4 py-3 font-semibold text-slate-500">{label}</th>)}</tr></thead><tbody>{engines.map(engine=><tr key={idOfEngine(engine)} className="border-t"><td className="px-4 py-3 font-bold">{nameOfEngine(engine)}</td><td className="px-4 py-3">{formatValue(engine.unique_id)}</td><td className="px-4 py-3">{formatValue(engine.latest_cycle)}</td><td className="px-4 py-3 font-bold">{engine.predicted_rul} cycles</td><td className="px-4 py-3"><Badge tone={statusTone(engine.health_status)}>{engine.health_status??'Not evaluated'}</Badge></td></tr>)}</tbody></table></div></Card>:<EmptyState title="No predictions available" message="No verified test predictions are available for this dataset. Select FD001 or FD002, or check the saved evaluation."/>}</div>
}

export function GenericPlannedPage({ type }: { type: 'performance'|'maintenance' }) {
  return type === 'performance' ? <TFTResearchPage /> : <><FleetPage kind="maintenance" /><details className="mt-5"><summary className="cursor-pointer text-xs font-semibold text-slate-500">Technical maintenance response</summary><LegacyGenericPlannedPage type={type} /></details></>
}

function LegacyGenericPlannedPage({ type }: { type:'performance'|'maintenance' }) {
  const path = type === 'performance' ? plannedEndpoints.metrics : plannedEndpoints.maintenance
  const resource = usePlannedResource(path)
  const title = type === 'performance' ? 'Evaluation not completed' : 'Maintenance information unavailable'
  return <div className="space-y-5"><PageNotice>{type === 'performance' ? 'Metrics such as MAE and RMSE will be rendered dynamically when returned by the evaluation endpoint. Lower error values generally indicate closer predictions.' : 'Maintenance recommendations must come from actual predictions and backend-defined thresholds. Unevaluated equipment is never classified as healthy.'}</PageNotice>{resource.loading?<LoadingState label={`Checking ${type} availability…`}/>:resource.error?.status===404?<EmptyState title={title} message={`${path} is not implemented by the connected backend. No values or alerts are fabricated.`}/>:resource.error?<ErrorState message={resource.error.message} status={resource.error.status} onRetry={resource.refresh}/>:resource.data?<Card className="p-5"><SectionTitle title={type==='performance'?'Backend evaluation results':'Backend maintenance results'} /><DynamicResult value={resource.data}/></Card>:null}</div>
}

export function ArchitecturePage() {
  const { api, capabilities, refreshVersion } = useApi()
  const project = useResource((signal)=>api.getProject(signal),[api,refreshVersion],true)
  const [technical,setTechnical] = useState(false)
  const steps = technical ? [
    ['01', 'NASA C-MAPSS', 'FD001 and FD002 turbofan engine runs; 21 original sensor channels.'],
    ['02', 'Preprocessing', '14 selected features, training-fitted normalisation and 30-cycle sequences. RUL targets capped at 125 cycles.'],
    ['03', 'Diffusion Transformer', 'DiT1D generates synthetic sequences and denoises sensor windows for routing.'],
    ['04', 'Temporal router', 'Gradualness score selects short, long or both branches. Real TFT inputs use original preprocessed sequences.'],
    ['05', 'Dual-window TFT', '15 × 14 and 30 × 14 inputs. Variable selection, gated residual networks, LSTM, temporal attention and RUL regression.'],
    ['06', 'Prediction fusion', 'Select the routed branch, or combine both using weights fitted on validation data.'],
    ['07', 'Evaluation and API', 'Held-out test MAE, RMSE and capped NASA-style score. FastAPI serves saved results and model inference.'],
    ['08', 'PrognosAI dashboard', 'React and TypeScript present health estimates, maintenance priorities, alerts and research results.'],
  ] : [
    ['01', 'Collect sensor data', 'Use recorded equipment measurements to understand operating behaviour.'],
    ['02', 'Prepare the data', 'Clean and organise the sensor history into useful sequences.'],
    ['03', 'Analyse degradation', 'Diffusion and temporal routing identify the appropriate history length.'],
    ['04', 'Estimate remaining life', 'Short and long TFT models estimate remaining operating cycles.'],
    ['05', 'Plan maintenance', 'Review predicted equipment condition and prioritise inspections.'],
  ]
  return <div className="space-y-5">
    <Card className="p-6"><div className="flex flex-wrap items-start justify-between gap-4"><div>
      <h2 className="font-display text-2xl font-bold">{String(project.data?.project_name ?? project.data?.name ?? project.data?.project ?? 'Predictive Maintenance of Industrial Equipment')}</h2>
      <p className="mt-2 text-sm text-slate-500">Hybrid architecture · Diffusion and dual-window TFT</p>
    </div><div className="flex rounded-xl bg-slate-100 p-1"><button onClick={()=>setTechnical(false)} className={`rounded-xl px-3 py-2 text-xs font-bold ${!technical?'bg-white shadow-sm':''}`}>Simple</button><button onClick={()=>setTechnical(true)} className={`rounded-xl px-3 py-2 text-xs font-bold ${technical?'bg-white shadow-sm':''}`}>Technical</button></div></div></Card>
    <Card className="p-5"><SectionTitle title={technical?'Machine learning and application pipeline':'How the system works'} />
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">{steps.map(([number,name,description])=><div key={number} className="rounded-xl bg-slate-50 p-4"><span className="text-xs font-bold text-teal-700">{number}</span><p className="mt-2 text-sm font-bold">{name}</p><p className="mt-2 text-xs leading-5 text-slate-500">{description}</p></div>)}</div>
      {technical && <div className="mt-5 rounded-xl border border-slate-200 p-4 text-sm leading-6 text-slate-600"><strong>Current experimental scope:</strong> real-only routed TFT baselines for FD001 and FD002. Synthetic augmentation is a separate research experiment. Fleet health and notifications use evaluated test-window predictions, not continuous live sensor streams.</div>}
    </Card>
    {technical && capabilities && <Card className="p-5"><details><summary className="cursor-pointer text-sm font-bold">Backend capability metadata</summary><div className="mt-3"><DynamicResult value={capabilities}/></div></details></Card>}
    {project.error && <details className="rounded-xl border p-4"><summary className="cursor-pointer text-xs text-slate-500">Project metadata connection details</summary><ErrorState message={project.error.message} status={project.error.status} onRetry={project.refresh}/></details>}
  </div>
}

export function ConnectionPage() {
  const { baseUrl,setBaseUrl,connectionStatus,health,connectionError,lastConnectedAt,testConnection,refreshAll,monitorInterval,setMonitorInterval } = useApi()
  const [draft,setDraft] = useState(baseUrl)
  const [saved,setSaved] = useState(false)
  const save = () => { try { const url = new URL(draft); if (!['http:','https:'].includes(url.protocol)) throw new Error(); setBaseUrl(draft); setSaved(true); setTimeout(()=>setSaved(false),2500) } catch { setSaved(false) } }
  return <div className="space-y-5"><div className="grid gap-5 lg:grid-cols-[.9fr_1.1fr]"><Card className="p-5"><SectionTitle title="Backend connection" subtitle="The indicator is based only on GET /api/v1/health." /><div className="flex items-center gap-3"><span className={`flex h-11 w-11 items-center justify-center rounded-xl ${connectionStatus==='connected'?'bg-emerald-50 text-emerald-600':connectionStatus==='connecting'?'bg-amber-50 text-amber-600':'bg-red-50 text-red-600'}`}>{connectionStatus==='connected'?<Wifi className="h-5 w-5"/>:<WifiOff className="h-5 w-5"/>}</span><div><p className="text-sm font-bold capitalize">{connectionStatus}</p><p className="text-xs text-slate-400">{health?.api_version?`API version ${health.api_version}`:'API version unavailable'}</p></div></div><div className="mt-5 space-y-3 text-xs"><div className="flex justify-between border-t pt-3"><span className="text-slate-400">Last successful connection</span><strong>{lastConnectedAt?.toLocaleString()??'Never'}</strong></div><div className="flex justify-between border-t pt-3"><span className="text-slate-400">Health status</span><strong>{health?.status??'Unavailable'}</strong></div><div className="flex items-center justify-between border-t pt-3"><span className="text-slate-400">Connection monitoring</span><Select value={monitorInterval} onChange={event=>setMonitorInterval(Number(event.target.value))}><option value="0">Manual only</option><option value="30000">Every 30 seconds</option><option value="60000">Every minute</option><option value="300000">Every 5 minutes</option></Select></div></div>{connectionError&&<div className="mt-4"><ErrorState message={connectionError}/></div>}</Card><Card className="p-5"><SectionTitle title="API settings" subtitle="Change this to a deployed HTTPS URL when available." /><label className="text-xs font-bold text-slate-600">FastAPI base URL</label><input value={draft} onChange={event=>setDraft(event.target.value)} className="mt-2 h-11 w-full rounded-xl border border-slate-200 px-3 text-sm" placeholder="http://127.0.0.1:8000" /><div className="mt-4 flex flex-wrap gap-2"><Button onClick={save}><Settings className="h-4 w-4"/>Save URL</Button><Button variant="secondary" onClick={testConnection}><Wifi className="h-4 w-4"/>Test connection</Button><Button variant="secondary" onClick={refreshAll}><RefreshCw className="h-4 w-4"/>Refresh data</Button></div>{saved&&<p className="mt-3 text-xs font-semibold text-emerald-700">Connection URL saved. Data selections were reset.</p>}</Card></div><PageNotice>Figma-hosted or HTTPS frontends may be unable to access <strong>127.0.0.1</strong> on your computer. Browser mixed-content and CORS rules cannot be bypassed by the frontend. Configure FastAPI CORS for the frontend origin and use an accessible HTTPS backend when deployed.</PageNotice></div>
}

function HelpPageWithOriginalContent({ goTo }: { goTo:(page:PageId)=>void }) {
  const terms:Record<string,string>={RUL:'Remaining Useful Life: an estimate of additional operating cycles before the modelled failure point.','Operating cycle':'A recorded step in an equipment run. Cycles are not converted to time without a valid backend conversion.',Sensor:'A recorded equipment signal. Names and units are displayed only when documented by the backend.',Preprocessing:'Steps that turn raw records into model-ready data.',Diffusion:'A model family that can learn denoising or data generation when implemented and trained.','Synthetic data':'New samples genuinely produced by a trained generative model.',Denoising:'Reducing unwanted noise while preserving useful patterns.',TFT:'Temporal Fusion Transformer, a model for interpretable time-series learning.','Short window':'A sequence containing fewer recent operating cycles.','Long window':'A sequence containing a broader operating history.','Intelligent routing':'A backend method that assigns each window to an appropriate temporal branch.',MAE:'Average absolute difference between actual and predicted values.',RMSE:'An error measure that gives larger mistakes more influence.',PCA:'A projection technique used to compare high-dimensional distributions.'}
  const [query,setQuery]=useState('')
  const visible=Object.entries(terms).filter(([key,value])=>`${key} ${value}`.toLowerCase().includes(query.toLowerCase()))
  return <div className="space-y-5"><Card className="bg-[#153d5d] p-7 text-white"><h2 className="font-display text-2xl font-bold">How can we help?</h2><div className="relative mt-5"><Search className="absolute left-3 top-3 h-4 w-4 text-slate-400"/><input value={query} onChange={event=>setQuery(event.target.value)} placeholder="Search the glossary…" className="h-10 w-full rounded-xl bg-white pl-9 pr-3 text-sm text-slate-800"/></div></Card><div className="grid gap-5 lg:grid-cols-[.8fr_1.2fr]"><Card className="p-5"><SectionTitle title="Common tasks"/><div className="space-y-2">{[['Connect the backend','connection'],['Choose a dataset','datasets'],['Find equipment','equipment'],['Understand sensor readings','sensors'],['Check model availability','prediction']].map(([label,page])=><button key={label} onClick={()=>goTo(page as PageId)} className="flex w-full items-center justify-between rounded-xl border p-3 text-left text-sm font-semibold text-slate-600 hover:bg-slate-50">{label}<ChevronRight className="h-4 w-4"/></button>)}</div></Card><Card className="p-5"><SectionTitle title="Glossary"/><div className="space-y-2">{visible.map(([term,definition])=><details key={term} className="rounded-xl border p-4"><summary className="cursor-pointer text-sm font-bold">{term}</summary><p className="mt-3 text-xs leading-5 text-slate-500">{definition}</p></details>)}</div></Card></div></div>
}

export function AboutPage() {
  const { api, refreshVersion } = useApi()
  const project=useResource((signal)=>api.getProject(signal),[api,refreshVersion],true)
  return <div className="space-y-5"><Card className="overflow-hidden"><div className="grid lg:grid-cols-[1.3fr_.7fr]"><div className="p-7"><h2 className="mt-5 font-display text-3xl font-extrabold leading-tight">{String(project.data?.project_name??project.data?.name??'Predictive Maintenance of Industrial Equipment')}</h2><p className="mt-4 text-sm leading-7 text-slate-500">{String(project.data?.ml_architecture??project.data?.architecture??project.data?.message??'Project metadata will appear when the backend is connected.')}</p></div><div className="flex items-center justify-center bg-[#153d5d] p-10"><Microscope className="h-28 w-28 text-teal-300/80"/></div></div></Card>{project.error&&<ErrorState message={project.error.message} status={project.error.status} onRetry={project.refresh}/>}<Card className="p-7">
      <h3 className="font-display text-xl font-bold text-slate-900">Project overview</h3>
      <p className="mt-3 text-sm leading-7 text-slate-600">PrognosAI is a research-oriented predictive maintenance platform that analyses multivariate equipment sensor data to estimate Remaining Useful Life (RUL) and support proactive maintenance planning. The proposed hybrid architecture combines diffusion-based synthetic data generation and denoising, intelligent temporal routing, and dual-window Temporal Fusion Transformer (TFT) models.</p>
      <p className="mt-3 text-sm leading-7 text-slate-600">The system uses NASA C-MAPSS turbofan engine benchmark data to investigate equipment degradation and provide interpretable predictions. An operator workspace translates model outputs into equipment condition indicators, maintenance priorities and alerts, while a research workspace exposes experimental results and model explanations.</p>
    </Card>
    <Card className="p-7">
      <h3 className="font-display text-xl font-bold text-slate-900">Core capabilities</h3>
      <div className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {[
          ['📊', 'Sensor data analysis', 'Explore historical sensor readings, preprocessing and model-ready temporal windows.'],
          ['🧠', 'Diffusion Transformer', 'Generate synthetic sensor sequences and denoise inputs for temporal routing.'],
          ['🔀', 'Intelligent temporal routing', 'Assign sensor sequences to short, long or both temporal branches based on degradation patterns.'],
          ['⏳', 'Dual-window TFT', 'Estimate remaining useful life using independently trained 15-cycle and 30-cycle models.'],
          ['🔍', 'Model explainability', 'Review variable-selection weights, temporal attention, prediction errors and evaluation metrics.'],
          ['🛠️', 'Maintenance decision support', 'Review estimated equipment condition, maintenance priorities and in-app alerts.'],
        ].map(([symbol, title, description]) => (
          <div key={title} className="rounded-xl border border-slate-200 p-4">
            <span className="text-xl" aria-hidden="true">{symbol}</span>
            <h4 className="mt-2 text-sm font-bold text-slate-800">{title}</h4>
            <p className="mt-2 text-xs leading-6 text-slate-600">{description}</p>
          </div>
        ))}
      </div>
    </Card>
    <Card className="p-7">
      <h3 className="font-display text-xl font-bold text-slate-900">System workflow</h3>
      <div className="mt-4 flex flex-wrap items-center gap-2">
        {['Sensor data', 'Preprocessing', 'Diffusion & routing', 'Dual-window TFT', 'RUL prediction', 'Maintenance insights'].map((step, index) => (
          <div key={step} className="flex items-center gap-2">
            {index > 0 && <span className="text-slate-400" aria-hidden="true">→</span>}
            <span className="rounded-lg bg-slate-100 px-3 py-2 text-xs font-semibold text-slate-700">{step}</span>
          </div>
        ))}
      </div>
      <h3 className="mt-6 font-display text-lg font-bold text-slate-900">Technology stack</h3>
      <div className="mt-3 flex flex-wrap gap-2">
        {['Python', 'PyTorch', 'NumPy', 'FastAPI', 'React', 'TypeScript', 'Tailwind CSS', 'Recharts', 'NASA C-MAPSS'].map(tech => (
          <span key={tech} className="rounded-full border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-600">{tech}</span>
        ))}
      </div>
      <p className="mt-5 text-xs leading-6 text-slate-500">Research scope: FD001 and FD002 benchmark experiments. Current TFT baselines use real training data; the contribution of synthetic augmentation requires separate validation. Maintenance indicators are research decision-support estimates, not certified safety assessments or live equipment diagnostics.</p>
    </Card></div>
}

export function NotificationsPage() {
  return <FleetPage kind="notifications" />
}

// Dataset-specific sensor documentation; existing pages retain all behaviour.
export function SensorPage() { return <div className="space-y-5"><SensorPageWithOriginalContent/><SensorReference/></div> }
export function EquipmentPage(props: Parameters<typeof EquipmentPageWithOriginalContent>[0]) { return <div className="space-y-5"><EquipmentPageWithOriginalContent {...props}/><SensorReference/></div> }
export function HelpPage(props: Parameters<typeof HelpPageWithOriginalContent>[0]) { return <div className="space-y-5"><HelpPageWithOriginalContent {...props}/><SensorReference/><SensorLearningDiagrams/></div> }
export function FutureFeaturePage(props: Parameters<typeof FutureFeaturePageWithOriginalContent>[0]) { return <div className="space-y-5"><FutureFeaturePageWithOriginalContent {...props}/>{props.kind==='preprocessing'&&<SensorReference selectedOnly/>}</div> }
