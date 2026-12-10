import { EnginePicker } from '../EnginePicker'
import { useEffect, useRef, useState } from 'react'
import { Play } from 'lucide-react'
import { datasetId, datasetName, useApi } from '../../api/context'
import { plannedEndpoints } from '../../api/endpoints'
import { useResource } from '../../hooks/useResource'
import type { EnginesResponse, UnknownRecord } from '../../api/types'
import { Button, Card, DynamicFields, EmptyState, ErrorState, LoadingState, SectionTitle, Select } from '../ui'
import { asRecord, modelRecords, numberValue } from './data'
import { SensorVariableImportance } from './SensorVariableImportance'
import { TemporalAttentionVisualization } from './TemporalAttentionVisualization'
import { RawBackendDetails } from './TFTPanel'

type Variant = 'real_only' | 'augmented'
type Mode = 'auto' | 'short' | 'long' | 'average'
const fmt = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(2)} cycles` : 'Unavailable'

export function DualWindowPredictionPage() {
  const { datasets, selectedDatasetId, setSelectedDatasetId, baseUrl, refreshVersion } = useApi()
  const [variant,setVariant] = useState<Variant>('real_only')
  return <div className="space-y-5">
    <Card className="p-5"><SectionTitle title="Prediction dataset" subtitle="Final saved test window per engine" />
      <Select value={selectedDatasetId} onChange={e=>setSelectedDatasetId(e.target.value)}>
        <option value="">Select dataset…</option>{datasets.map(d=><option key={datasetId(d)} value={datasetId(d)}>{datasetName(d)}</option>)}
      </Select>
      <label className="mt-4 block text-xs font-bold text-slate-600">Training experiment<Select className="mt-2" value={variant} onChange={e=>setVariant(e.target.value as Variant)}><option value="real_only">Real-only baseline</option><option value="augmented">Diffusion-augmented TFT (preliminary)</option></Select></label>
    </Card>
    {['FD001','FD002'].includes(selectedDatasetId) ? <PredictionBody key={`${baseUrl}-${selectedDatasetId}-${refreshVersion}-${variant}`} variant={variant} /> : <EmptyState title="TFT unavailable" message="Select FD001 or FD002. Other datasets have not been trained." />}
  </div>
}

function PredictionBody({variant}: {variant: Variant}) {
  const { api, selectedDatasetId } = useApi()
  const engines = useResource<EnginesResponse>(signal=>api.getEngines(selectedDatasetId,'test',signal),[api,selectedDatasetId],true)
  const models = useResource<UnknownRecord>(signal=>api.getOptional<UnknownRecord>(`${plannedEndpoints.models}?dataset_id=${encodeURIComponent(selectedDatasetId)}&variant=${variant}`,signal),[api,selectedDatasetId,variant],true)
  const [engine,setEngine] = useState('')
  const [mode,setMode] = useState<Mode>('auto')
  const [result,setResult] = useState<UnknownRecord|null>(null)
  const [error,setError] = useState('')
  const [busy,setBusy] = useState(false)
  const request = useRef<AbortController|null>(null)
  useEffect(()=>()=>request.current?.abort(),[])
  const modelList = modelRecords(models.data)
  const contract = asRecord(models.data?.prediction_contract)
  const equipment = engines.data?.engines ?? []
  const ready = !models.loading && !models.error && !engines.loading && !engines.error && models.data?.dataset_id === selectedDatasetId && ['short','long'].every(b=>modelList.some(m=>m.branch===b && m.available===true && m.dataset_id===selectedDatasetId && m.variant===variant)) && contract?.method==='POST' && contract?.path===plannedEndpoints.predict && contract?.split==='test' && Array.isArray(contract?.modes) && contract.modes.includes(mode) && /^[1-9]\d*$/.test(engine) && equipment.some(e=>String(e.engine_id)===engine)
  const clear = () => { request.current?.abort(); setResult(null); setError(''); setBusy(false) }
  async function run() {
    if (!ready || busy) return
    const controller = new AbortController(); request.current?.abort(); request.current=controller
    setBusy(true); setError(''); setResult(null)
    try {
      const data = await api.request<UnknownRecord>(plannedEndpoints.predict,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:selectedDatasetId,engine_id:Number(engine),mode,variant}),signal:controller.signal})
      if (controller.signal.aborted) return
      if (data.dataset_id!==selectedDatasetId || data.engine_id!==Number(engine) || data.mode!==mode || data.variant!==variant || data.split!=='test' || numberValue(data,['predicted_rul'])===undefined) throw new Error('Prediction response does not match the selected test engine and mode.')
      setResult(data)
    } catch(e) { if(!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Prediction failed.') }
    finally { if(!controller.signal.aborted) setBusy(false) }
  }
  const branches = asRecord(result?.branches)
  return <div className="space-y-5">
    <Card className="p-5"><SectionTitle title="Prediction selection" subtitle="Uses the test split regardless of the global browsing split. No arbitrary live-stream prediction yet." />
      <div className="grid gap-3 md:grid-cols-2">
        <div><p className="mb-2 text-xs font-bold text-slate-600">Test equipment</p><EnginePicker options={equipment.map(e=>({value:String(e.engine_id),label:String(e.engine_name ?? `Engine ${e.engine_id}`)}))} value={engine} onChange={value=>{clear();setEngine(value)}} disabled={engines.loading}/></div>
        <label className="text-xs font-bold text-slate-600">Prediction mode<Select className="mt-2" value={mode} onChange={e=>{clear();setMode(e.target.value as Mode)}}><option value="auto">Automatic routing / validation fusion</option><option value="short">Short-window TFT</option><option value="long">Long-window TFT</option><option value="average">Equal-weight average</option></Select></label>
      </div>
      <div className="mt-4 flex items-center gap-3"><Button disabled={!ready || busy} onClick={run}><Play className="h-4 w-4" />{busy?'Running prediction…':'Run prediction'}</Button><span className="text-xs text-slate-500">{ready?'Both trained models available':'Select test equipment; both models and API contract required'}</span></div>
    </Card>
    {(engines.loading || models.loading) && <LoadingState label="Loading test equipment and TFT models…" />}
    {engines.error && <ErrorState message={engines.error.message} status={engines.error.status} onRetry={engines.refresh} />}
    {models.error && <ErrorState message={models.error.message} status={models.error.status} onRetry={models.refresh} />}
    {error && <div role="alert" className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</div>}
    <Card className="p-5"><SectionTitle title="Prediction result" subtitle={`${variant === 'real_only' ? 'Real-only baseline' : 'Diffusion-augmented TFT (preliminary)'} · RUL in operating cycles`} />
    {result ? <>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">{[['Final predicted RUL',result.predicted_rul],['Short TFT',result.short_rul],['Long TFT',result.long_rul],['Actual RUL (raw)',result.actual_rul],['Actual RUL (capped)',result.actual_rul_capped]].map(([label,value])=><div key={String(label)} className="rounded-xl bg-slate-50 p-4"><p className="text-xs text-slate-500">{String(label)}</p><p className="mt-2 text-xl font-bold text-slate-800">{fmt(value)}</p></div>)}</div>
      <div className="mt-4 rounded-xl bg-teal-50 p-4 text-sm text-teal-900"><strong>Saved router decision:</strong> {String(result.route ?? 'Unavailable')} · <strong>Requested mode:</strong> {mode}. {mode==='auto'?'Auto uses the saved diffusion route; Both uses validation-fitted weights.':'Manual mode overrides the router decision.'}</div>
      {asRecord(result.fusion) && <div className="mt-4"><DynamicFields value={asRecord(result.fusion)!} /></div>}
      <p className="mt-3 text-xs text-slate-500">Predictions are capped-model estimates. Raw actual RUL is a reference label, not an input.</p>
    </> : <EmptyState title="No prediction yet" message="Choose a test engine and run the trained models." />}
    </Card>
    {result && <><div className="grid gap-5 xl:grid-cols-2"><SensorVariableImportance explainability={asRecord(branches?.short)} branch="Short TFT · selected engine" /><SensorVariableImportance explainability={asRecord(branches?.long)} branch="Long TFT · selected engine" /><TemporalAttentionVisualization explainability={asRecord(branches?.short)} branch="Short TFT · selected engine" /><TemporalAttentionVisualization explainability={asRecord(branches?.long)} branch="Long TFT · selected engine" /></div><RawBackendDetails values={[{label:'Prediction response',value:result}]} /></>}
  </div>
}
