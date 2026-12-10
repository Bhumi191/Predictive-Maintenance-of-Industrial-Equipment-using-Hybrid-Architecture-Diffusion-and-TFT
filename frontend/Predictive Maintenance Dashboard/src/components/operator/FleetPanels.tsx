import { useEffect, useMemo, useState } from 'react'
import { Bell, RefreshCw, Wrench } from 'lucide-react'
import { useApi } from '../../api/context'
import type { ApiClient } from '../../api/client'
import type { DatasetSplit, EngineSummary, EnginesResponse } from '../../api/types'
import { useResource } from '../../hooks/useResource'
import { Badge, Button, Card, EmptyState, ErrorState, LoadingState, SectionTitle, Select } from '../ui'

type Severity = 'critical' | 'attention' | 'healthy' | 'unknown'
type FleetEngine = EngineSummary & { dataset_id: string; severity: Severity; recommendation: string; route: string | null }
type FleetAlert = { id: string; dataset_id: string; engine_id: number; engine_name: string; severity: 'critical' | 'attention'; predicted_rul: number; message: string; evaluated_at: string | null }
export interface FleetResponse extends EnginesResponse {
  engines: FleetEngine[]; counts: Record<Severity, number>; alerts: FleetAlert[]; total_alerts: number;
  notes: { dataset_id: string; message: string }[]; policy: { critical_at_or_below: number; attention_at_or_below: number }; source: string;
}
const tones = { critical: 'red', attention: 'amber', healthy: 'green', unknown: 'grey' } as const
const labels = { critical: 'Critical', attention: 'Maintenance soon', healthy: 'Healthy (estimated)', unknown: 'Not evaluated' }
const rul = (v: unknown) => typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(2)} cycles` : 'Not evaluated'
const severityOf = (e: EngineSummary): Severity => e.severity === 'critical' || e.severity === 'attention' || e.severity === 'healthy' ? e.severity : 'unknown'

export async function fetchFleetEngines(api: ApiClient, datasetId: string, split: DatasetSplit, signal?: AbortSignal): Promise<FleetResponse> {
  const data = await api.request<FleetResponse>(`/api/v1/fleet-health?dataset_id=${encodeURIComponent(datasetId)}&split=${split}&variant=real_only`, { signal })
  if (data.dataset_id !== datasetId || data.split !== split || !Array.isArray(data.engines) || !data.counts || !data.policy) throw new Error('Fleet response does not match selected dataset and split.')
  return data
}

// Merge only prediction fields; preserve existing raw sensor and detail data.
export function withFleetHealth<T extends EngineSummary>(details: T | null, fleet: EnginesResponse | null, datasetId: string, split: DatasetSplit): T | null {
  if (!details || details.dataset_id !== datasetId || details.split !== split || fleet?.dataset_id !== datasetId || fleet?.split !== split) return details
  const row = fleet.engines?.find(e => String(e.engine_id) === String(details.engine_id))
  return row ? { ...details, predicted_rul: row.predicted_rul, health_status: row.health_status, severity: row.severity, recommendation: row.recommendation } : details
}

function PolicyNote({ data }: { data: FleetResponse }) {
  return <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs leading-5 text-slate-600">
    <p><strong>How to read the status:</strong> Critical ≤ {data.policy.critical_at_or_below} cycles; maintenance soon ≤ {data.policy.attention_at_or_below} cycles; above that, healthy (estimated). Missing predictions stay unevaluated.</p>
    <p>Uses saved real-only TFT predictions on the last recorded test window per engine. These demo thresholds do not certify physical health or safety.</p>
    {data.notes.map(note=><p key={note.dataset_id} className="text-amber-800"><strong>{note.dataset_id}:</strong> {note.message}</p>)}
  </div>
}

export function FleetOverviewNotice({ data, onMaintenance, onNotifications }: { data: EnginesResponse | null; onMaintenance: () => void; onNotifications: () => void }) {
  const fleet = data as FleetResponse | null
  if (!fleet?.counts || !fleet.policy) return null
  const n = fleet.counts.critical + fleet.counts.attention
  return <Card className="p-5"><SectionTitle title="What needs attention?" subtitle="Simple maintenance priorities derived from predicted remaining life" />
    <div className="mb-3 flex flex-wrap items-center justify-between gap-3"><div><p className="text-xl font-bold text-slate-800">{n} equipment units need attention</p><p className="mt-1 text-xs text-slate-500">{fleet.counts.critical} critical · {fleet.counts.attention} maintenance soon · {fleet.counts.unknown} not evaluated</p></div><div className="flex flex-wrap gap-2"><Button onClick={onMaintenance}><Wrench className="h-4 w-4"/>Maintenance priorities</Button><Button variant="secondary" onClick={onNotifications}><Bell className="h-4 w-4"/>Alerts ({n})</Button></div></div><PolicyNote data={fleet}/>
  </Card>
}

function readAcknowledged(key: string): string[] {
  try { const v: unknown = JSON.parse(localStorage.getItem(key) || '[]'); return Array.isArray(v) ? v.filter((x): x is string=>typeof x === 'string') : [] } catch { return [] }
}

export function FleetPage({ kind }: { kind: 'maintenance' | 'notifications' }) {
  const { api, baseUrl, selectedDatasetId, refreshVersion } = useApi()
  const [scope, setScope] = useState<'selected' | 'all'>('selected')
  const dataset = scope === 'all' ? 'all' : selectedDatasetId
  const resource = useResource<FleetResponse>(signal=>api.request<FleetResponse>(`/api/v1/${kind}?dataset_id=${encodeURIComponent(dataset)}&variant=real_only`,{signal}),[api,kind,dataset,refreshVersion],Boolean(dataset))
  const [filter,setFilter] = useState('all')
  const [query,setQuery] = useState('')
  const [page,setPage] = useState(1)
  const [onlyUnread,setOnlyUnread] = useState(false)
  const ackKey = `prognosai-alerts-v1:${baseUrl}`
  const [ack,setAck] = useState<string[]>(()=>readAcknowledged(ackKey))
  useEffect(()=>setAck(readAcknowledged(ackKey)),[ackKey])
  useEffect(()=>setPage(1),[dataset,filter,query,onlyUnread,kind])
  function acknowledge(ids: string[]) {
    const next = Array.from(new Set([...ack,...ids]))
    setAck(next)
    try { localStorage.setItem(ackKey,JSON.stringify(next)) } catch { /* session-only acknowledgement */ }
  }
  const data = resource.data?.dataset_id === dataset && resource.data.split === 'test' ? resource.data : null
  const rows = useMemo(()=> (data?.engines ?? []).filter(e=>(filter==='all'||severityOf(e)===filter) && `${e.dataset_id} ${e.engine_name} ${e.engine_id}`.toLowerCase().includes(query.toLowerCase())),[data,filter,query])
  const alerts = (data?.alerts ?? []).filter(a=>(filter==='all'||a.severity===filter) && (!onlyUnread||!ack.includes(a.id)) && `${a.dataset_id} ${a.engine_name} ${a.engine_id}`.toLowerCase().includes(query.toLowerCase()))
  const unread = (data?.alerts ?? []).filter(a=>!ack.includes(a.id))
  const total = kind==='maintenance'?rows.length:alerts.length
  const pages = Math.max(1,Math.ceil(total/20)), current = Math.min(page,pages)
  return <div className="space-y-5">
    <Card className="p-5"><SectionTitle title={kind==='maintenance'?'Equipment maintenance priorities':'Maintenance notifications'} subtitle="Final saved test windows · real-only TFT baseline · ordered by urgency" action={<Button variant="secondary" onClick={resource.refresh}><RefreshCw className="h-4 w-4"/>Refresh</Button>}/>
      <label className="text-xs font-bold text-slate-600">Equipment scope<Select className="mt-2" value={scope} onChange={e=>setScope(e.target.value as 'selected'|'all')}><option value="selected">Selected dataset ({selectedDatasetId || 'none'})</option><option value="all">All available test datasets</option></Select></label>
    </Card>
    {!dataset?<EmptyState title="Select a dataset" message="Choose a dataset or select all test datasets."/>:resource.loading?<LoadingState label="Loading equipment health…"/>:resource.error?<ErrorState message={resource.error.message} status={resource.error.status} onRetry={resource.refresh}/>:data? <>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">{[['Total equipment',data.total_engines],['Healthy (estimated)',data.counts.healthy],['Maintenance soon',data.counts.attention],['Critical',data.counts.critical],['Not evaluated',data.counts.unknown]].map(([name,n])=><Card key={String(name)} className="p-4"><p className="text-xs font-semibold text-slate-500">{name}</p><p className="mt-2 text-2xl font-bold text-slate-800">{n}</p></Card>)}</div>
      <PolicyNote data={data}/>
      <Card className="p-5"><div className="mb-4 flex flex-wrap items-center gap-3"><input className="h-10 min-w-40 flex-1 rounded-xl border border-slate-200 px-3 text-sm" value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search dataset or engine…"/><Select value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">All statuses</option><option value="critical">Critical</option><option value="attention">Maintenance soon</option>{kind==='maintenance'&&<><option value="healthy">Healthy</option><option value="unknown">Not evaluated</option></>}</Select></div>
        {kind==='maintenance'? <><div className="overflow-x-auto"><table className="w-full min-w-[650px] text-left text-xs"><thead><tr className="bg-slate-50">{['Equipment','Dataset','Predicted RUL','Health status','What should I do?'].map(h=><th className="p-3 text-slate-600" key={h}>{h}</th>)}</tr></thead><tbody>{rows.slice((current-1)*20,current*20).map(e=><tr key={`${e.dataset_id}:${e.engine_id}`} className="border-t border-slate-100"><td className="p-3 font-bold">{e.engine_name ?? String(e.engine_id)}</td><td className="p-3">{e.dataset_id}</td><td className="p-3 font-semibold">{rul(e.predicted_rul)}</td><td className="p-3"><Badge tone={tones[severityOf(e)]}>{labels[severityOf(e)]}</Badge></td><td className="p-3 text-slate-600">{e.recommendation}</td></tr>)}</tbody></table></div>{!rows.length&&<EmptyState title="No matching equipment" message="Try changing the status or search filter."/>}</>:
        <><div className="mb-3 flex flex-wrap items-center justify-between gap-2"><p className="text-sm font-bold">{unread.length} unacknowledged of {data.total_alerts} current alerts</p><Button variant="secondary" disabled={!unread.length} onClick={()=>acknowledge(unread.map(a=>a.id))}>Acknowledge all</Button></div><label className="mb-4 flex items-center gap-2 text-xs text-slate-600"><input type="checkbox" checked={onlyUnread} onChange={e=>setOnlyUnread(e.target.checked)}/>Show unacknowledged only</label>{alerts.slice((current-1)*20,current*20).map(a=><div key={a.id} className="flex flex-wrap items-start justify-between gap-3 border-t border-slate-100 py-4"><div className="flex-1"><Badge tone={tones[a.severity]}>{labels[a.severity]}</Badge><p className="mt-2 text-sm font-bold">{a.dataset_id} · {a.engine_name}</p><p className="mt-1 text-xs text-slate-600">Predicted RUL: {rul(a.predicted_rul)}. {a.message}</p><p className="mt-1 text-[10px] text-slate-400">Evaluation saved: {a.evaluated_at?new Date(a.evaluated_at).toLocaleString():'Unavailable'}</p></div><Button variant="secondary" disabled={ack.includes(a.id)} onClick={()=>acknowledge([a.id])}>{ack.includes(a.id)?'Acknowledged':'Acknowledge'}</Button></div>)}{!alerts.length&&<EmptyState title="No matching alerts" message="No alerts match these filters. Unevaluated equipment is not considered safe."/>}<p className="mt-3 text-xs text-slate-500">Acknowledgement is stored on this browser only. It does not resolve a maintenance task or change the model prediction. Alerts are refreshed from saved evaluations, not pushed from a live sensor stream.</p></>}
        <div className="mt-4 flex items-center justify-between gap-2"><p className="text-xs text-slate-500">Page {current} of {pages} · {total} records</p><div className="flex gap-2"><Button variant="secondary" disabled={current<=1} onClick={()=>setPage(current-1)}>Previous</Button><Button variant="secondary" disabled={current>=pages} onClick={()=>setPage(current+1)}>Next</Button></div></div>
      </Card>
    </>:<EmptyState title="Health data unavailable" message="Refresh the page to load a verified equipment snapshot."/>}
  </div>
}
