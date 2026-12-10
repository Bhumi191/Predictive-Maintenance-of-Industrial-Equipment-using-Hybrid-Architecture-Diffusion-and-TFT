import { useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useApi } from '../api/context'
import { useResource } from '../hooks/useResource'

// Response types describe the two read-only research endpoints.
type Statistics = { minimum: number; maximum: number; mean: number; std: number }
type CheckpointInventory = { dataset_id: string; note: string; checkpoints: { filename: string; status: string; configuration: Record<string, {label: string; value: string | number | boolean}> }[] }
// C-MAPSS sensor descriptions: https://www.mdpi.com/1424-8220/20/22/6626 (Table 2).
const sensorMeaning: Record<string, string> = {
  s2: 'Temperature after the low-pressure compressor', s3: 'Temperature after the high-pressure compressor',
  s4: 'Temperature after the low-pressure turbine', s7: 'Pressure after the high-pressure compressor',
  s8: 'Fan rotational speed', s9: 'Core rotational speed', s11: 'Static pressure after the high-pressure compressor',
  s12: 'Fuel flow relative to compressor outlet static pressure', s13: 'Corrected fan speed', s14: 'Corrected core speed',
  s15: 'Bypass ratio', s17: 'Bleed enthalpy', s20: 'High-pressure turbine coolant bleed flow', s21: 'Low-pressure turbine coolant bleed flow'
}
const configMeaning: Record<string,string> = {n_feat:'Number of input sensor channels.',seq_len:'Time steps expected by the model.',d:'Width of the hidden representation.',depth:'Number of Transformer blocks.',heads:'Parallel attention heads.',diffusion_steps:'Number of training diffusion timesteps.',schedule:'How the noise level changes over diffusion timesteps.',mlp_ratio:'Expansion factor of the feed-forward layers.',drop:'Dropout probability.'}
type Series = {
  dataset_id: string; experiment: string; window: number; feature: number;
  window_count: number; feature_count: number; window_length: number;
  short_length: number | null; short_matches_long_tail: boolean | null;
  source_file: string; rul: number | null; rul_scale: string;
  saved_regime: number | null; source_index: number | null;
  sensor_names?: string[]; sensor_order_note?: string;
  reference_available?: boolean; reference_note?: string;
  output_statistics?: Statistics | null; reference_statistics?: Statistics | null;
  readings: { step: number; value: number | null; short?: number | null; reference?: number | null }[];
}
type Routing = {
  dataset_id: string; split: string; window: number; window_count: number;
  gradualness: number | null; branch: string; lower_threshold: number;
  upper_threshold: number; short_window: number; long_window: number;
  explanation: string; saved_regime: number | null;
  distribution: { branch: string; count: number; percentage: number }[];
}
const inputClass = 'mt-1 block w-full rounded-xl border border-slate-200 bg-white p-2 text-sm'
const fmt = (v: number | null) => v == null ? 'Not available' : v.toLocaleString('en-IN', { maximumFractionDigits: 6 })

// Window controls use one-based labels, while the API uses zero-based indices.
function IndexControl({ label, value, count, change }: { label: string; value: number; count: number; change: (n: number) => void }) {
  return <label className="text-sm font-semibold text-slate-700">{label}
    <div className="mt-1 flex items-center gap-2">
      <button type="button" className="rounded-lg border px-3 py-2 disabled:opacity-40" disabled={value === 0} onClick={() => change(value - 1)}>−</button>
      <span className="flex-1 text-center tabular-nums">{value + 1} / {count || '—'}</span>
      <button type="button" className="rounded-lg border px-3 py-2 disabled:opacity-40" disabled={!count || value + 1 >= count} onClick={() => change(value + 1)}>+</button>
    </div>
    {count > 1 && <input aria-label={label} className="mt-2 w-full accent-teal-700" type="range" min={0} max={count - 1} value={value} onChange={e => change(Number(e.target.value))} />}
  </label>
}

function Info({ label, value, text }: { label: string; value: string; text: string }) {
  return <div className="rounded-xl border border-slate-200 p-3"><p className="text-xs font-semibold text-slate-500">{label}</p><p className="mt-1 break-words text-lg font-bold text-[#153d5d]">{value}</p><p className="mt-1 text-xs leading-5 text-slate-500">{text}</p></div>
}

// Checkpoint metadata is separate from the sequence request and does not retrain a model.
function CheckpointPanel() {
  const {api, selectedDatasetId, refreshVersion} = useApi()
  const [expanded, setExpanded] = useState(false)
  const data = useResource<CheckpointInventory>(signal => api.getOptional<CheckpointInventory>(`/api/v1/research/checkpoints?dataset_id=${encodeURIComponent(selectedDatasetId)}`, signal), [api, selectedDatasetId, refreshVersion, expanded], Boolean(selectedDatasetId) && expanded)
  return <details onToggle={e => setExpanded(e.currentTarget.open)} className="rounded-xl border border-slate-200 p-4"><summary className="cursor-pointer font-bold">Saved model configuration</summary>
    {data.loading ? <p className="mt-3 text-sm">Reading checkpoint metadata…</p> : data.error ? <p className="mt-3 text-sm text-red-700">{data.error.message}</p> : data.data?.dataset_id === selectedDatasetId ? <div className="mt-3 space-y-4"><p className="text-sm text-slate-500">{data.data.note}</p>{data.data.checkpoints.map(c => <div key={c.filename} className="rounded-xl border p-3"><h4 className="break-all font-bold">{c.filename}</h4><p className="mb-3 text-xs text-slate-500">{c.status}</p><div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">{Object.entries(c.configuration).map(([key,item]) => <Info key={key} label={item.label} value={String(item.value)} text={configMeaning[key] ?? 'Stored checkpoint parameter.'}/>)}</div></div>)}{!data.data.checkpoints.length && <p>No checkpoint files found.</p>}</div> : <p className="mt-3 text-sm">No checkpoint metadata available.</p>}
  </details>
}

function DiffusionExplorer() {
  const { api, selectedDatasetId, refreshVersion } = useApi()
  const [experiment, setExperiment] = useState('diffusion')
  const [window, setWindow] = useState(0)
  const [feature, setFeature] = useState(0)
  const query = new URLSearchParams({ dataset_id: selectedDatasetId, experiment, window: String(window), feature: String(feature) })
  // Reuse the project's existing request cancellation and refresh hook.
  const resource = useResource<Series>(signal => api.getOptional<Series>(`/api/v1/research/series?${query}`, signal), [api, selectedDatasetId, experiment, window, feature, refreshVersion], Boolean(selectedDatasetId))
  const d = resource.data
  const current = d && d.dataset_id === selectedDatasetId && d.experiment === experiment && d.window === window && d.feature === feature ? d : null
  const count = d?.dataset_id === selectedDatasetId && d.experiment === experiment ? d.window_count : 0
  const features = d?.dataset_id === selectedDatasetId && d.experiment === experiment ? d.feature_count : 0
  return <section className="space-y-4 rounded-xl border border-slate-200 p-4">
    <h3 className="text-lg font-bold text-slate-800">Interactive diffusion explorer</h3>
    <p className="text-sm text-slate-500">Explore saved experiment data. The global Training/Testing selector does not change these saved experiment files.</p>
    <div className="grid gap-4 lg:grid-cols-3">
      <label className="text-sm font-semibold text-slate-700">Experiment<select className={inputClass} value={experiment} onChange={e => {setExperiment(e.target.value); setWindow(0); setFeature(0)}}><option value="diffusion">Larger diffusion experiment</option><option value="joint">Separate joint synthetic experiment</option><option value="dual">Short vs long window</option></select></label>
      <IndexControl label="Window" value={window} count={count} change={setWindow}/>
      <label className="text-sm font-semibold text-slate-700">Sensor feature<select className={inputClass} disabled={!features} value={feature} onChange={e => setFeature(Number(e.target.value))}>{Array.from({length: features || 1}, (_, i) => <option key={i} value={i}>{d?.sensor_names?.[i] ? `Feature ${i} · ${d.sensor_names[i]} (expected)` : `Feature ${i}`}</option>)}</select></label>
    </div>
    {resource.loading ? <p>Loading saved values…</p> : resource.error ? <p role="alert" className="text-sm text-red-700">{resource.error.message}</p> : current ? <>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Info label="Saved windows" value={fmt(current.window_count)} text="Number of sequences in this specific file."/>
        <Info label="RUL label / condition" value={fmt(current.rul)} text={current.rul_scale + '. Not a TFT prediction.'}/>
        <Info label="Saved regime" value={fmt(current.saved_regime)} text="Stored experiment value; distinct from the final routing score."/>
        <Info label="Source index" value={fmt(current.source_index)} text="Stored source reference, not an engine ID."/>
      </div>
      {current.sensor_names?.[feature] && <p className="text-sm leading-6 text-slate-600"><strong>Expected sensor: {current.sensor_names[feature]}</strong> — {sensorMeaning[current.sensor_names[feature]]}. {current.sensor_order_note}</p>}
      <div className="h-[320px] w-full"><ResponsiveContainer width="100%" height="100%"><LineChart data={current.readings}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="step" label={{value:'Step in window',position:'insideBottom',offset:-3}}/><YAxis/><Tooltip/><Legend verticalAlign="top"/><Line type="linear" dataKey="value" name={experiment === 'dual' ? 'Long window' : 'Saved diffusion output'} stroke="#0d9488" dot={false} isAnimationActive={false}/>{current.reference_available && <Line type="linear" dataKey="reference" name="Candidate source (training)" stroke="#d97706" strokeDasharray="5 3" dot={false} isAnimationActive={false}/>} {experiment === 'dual' && <Line type="linear" dataKey="short" name="Short window" stroke="#2563eb" strokeDasharray="5 3" dot={false} isAnimationActive={false}/>}</LineChart></ResponsiveContainer></div>
      <p className="text-sm leading-6 text-slate-600">{experiment === 'dual' ? `The short window contains ${current.short_length} steps and is aligned to the end of the ${current.window_length}-step long window. ${current.short_matches_long_tail ? 'The saved short window matches the long-window tail.' : 'The stored short window does not exactly match the long-window tail.'}` : 'This curve shows the saved diffusion output for one feature. Values are on the stored normalised scale, not physical sensor units. It is not an accuracy or denoising-quality measurement.'}</p>
      <p className="text-sm leading-6 text-slate-600">{current.reference_note}</p>
      {current.output_statistics && <div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead><tr className="bg-slate-50"><th className="p-2">Selected feature</th><th className="p-2">Min</th><th className="p-2">Max</th><th className="p-2">Mean</th><th className="p-2">Std. dev.</th></tr></thead><tbody>{([{label:'Saved output',stats:current.output_statistics},{label:'Candidate source',stats:current.reference_statistics}]).map(item=>item.stats && <tr className="border-t" key={item.label}><td className="p-2">{item.label}</td>{(['minimum','maximum','mean','std'] as const).map(k=><td key={k} className="p-2">{fmt(item.stats![k])}</td>)}</tr>)}</tbody></table><p className="mt-2 text-xs text-slate-500">Statistics describe the selected window, not model accuracy. Standard deviation describes variation around the mean.</p></div>}
      <p className="text-xs text-slate-400">Source: {current.source_file}</p>
    </> : <p className="text-sm text-slate-500">No sequence loaded.</p>}
    <CheckpointPanel/>
  </section>
}

function RoutingExplorer() {
  const { api, selectedDatasetId, refreshVersion } = useApi()
  const [split, setSplit] = useState('synthetic')
  const [window, setWindow] = useState(0)
  const query = new URLSearchParams({dataset_id: selectedDatasetId, split, window: String(window)})
  const resource = useResource<Routing>(signal => api.getOptional<Routing>(`/api/v1/research/routing-inspect?${query}`, signal), [api, selectedDatasetId, split, window, refreshVersion], Boolean(selectedDatasetId))
  const d = resource.data
  const current = d && d.dataset_id === selectedDatasetId && d.split === split && d.window === window ? d : null
  const count = d?.dataset_id === selectedDatasetId && d.split === split ? d.window_count : 0
  const colors: Record<string,string> = {short:'#477fbd',long:'#25968a',both:'#d5a34f'}
  return <section className="space-y-4 rounded-xl border border-slate-200 p-4">
    <h3 className="text-lg font-bold text-slate-800">Why was this window routed here?</h3>
    <p className="text-sm text-slate-500">Read saved decisions and compare the recalculated gradualness score to the actual dataset-specific thresholds. The saved generation regime is a separate value, not the final routing score.</p>
    <div className="grid gap-4 sm:grid-cols-2"><label className="text-sm font-semibold text-slate-700">Data split<select className={inputClass} value={split} onChange={e=>{setSplit(e.target.value);setWindow(0)}}><option value="synthetic">Synthetic</option><option value="train">Training</option><option value="val">Validation</option><option value="test">Testing</option></select></label><IndexControl label="Window" value={window} count={count} change={setWindow}/></div>
    {resource.loading ? <p>Loading saved decision…</p> : resource.error ? <p role="alert" className="text-sm text-red-700">{resource.error.message}</p> : current ? <>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4"><Info label="Gradualness" value={fmt(current.gradualness)} text="How closely the sensor window follows a smooth trend."/><Info label="Lower threshold" value={fmt(current.lower_threshold)} text="Below this value, select the short branch."/><Info label="Upper threshold" value={fmt(current.upper_threshold)} text="At or above this value, select the long branch."/><Info label="Saved branch" value={current.branch.toUpperCase()} text={`${current.short_window} short steps; ${current.long_window} long steps.`}/></div>
      {current.saved_regime != null && <Info label="Saved generation regime" value={fmt(current.saved_regime)} text="Stored diffusion experiment condition; the final gradualness score is recalculated for routing."/>}
      <p className="rounded-xl bg-teal-50 p-4 text-sm leading-6 text-teal-900">{current.explanation}</p>
      <h4 className="font-bold text-slate-700">Routing distribution · {fmt(current.window_count)} unique windows</h4>
      <div className="flex h-7 overflow-hidden rounded-lg">{current.distribution.map(item=><div key={item.branch} style={{width:`${item.percentage}%`,backgroundColor:colors[item.branch]}} title={`${item.branch}: ${item.percentage.toFixed(2)}%`}/>)}</div>
      <div className="grid grid-cols-3 gap-2">{current.distribution.map(item=><Info key={item.branch} label={item.branch === 'both' ? 'Both' : `${item.branch} only`} value={`${item.count} (${item.percentage.toFixed(1)}%)`} text="Saved assignments"/>)}</div>
      <p className="text-xs text-slate-500">Both means the sequence is eligible for both branches. This chart counts each window once. Routing is not a failure prediction.</p>
    </> : <p className="text-sm text-slate-500">No decision loaded.</p>}
  </section>
}

// Key by dataset so the controls reset when a different dataset is selected.
export default function InteractiveResearch({ kind }: { kind: 'preprocessing' | 'diffusion' | 'routing' }) {
  const { selectedDatasetId } = useApi()
  if (!selectedDatasetId || kind === 'preprocessing') return null
  return kind === 'diffusion' ? <DiffusionExplorer key={selectedDatasetId}/> : <RoutingExplorer key={selectedDatasetId}/>
}
