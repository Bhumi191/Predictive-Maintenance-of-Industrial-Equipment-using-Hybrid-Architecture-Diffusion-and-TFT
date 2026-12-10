import { BarChart, Bar, CartesianGrid, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { useApi } from '../../api/context';
import { plannedEndpoints } from '../../api/endpoints';
import type { UnknownRecord } from '../../api/types';
import { useResource } from '../../hooks/useResource';
import { LoadingState, ErrorState, EmptyState } from '../ui';
import { TFTPanel } from './TFTPanel';
import { metricRows } from './data';

export function AugmentationComparison() {
  const { api, selectedDatasetId, refreshVersion } = useApi();
  const path = `${plannedEndpoints.metrics}?dataset_id=${encodeURIComponent(selectedDatasetId)}`;
  const real = useResource<UnknownRecord>(s => api.getOptional<UnknownRecord>(`${path}&variant=real_only`, s), [api,path,refreshVersion], true);
  const aug = useResource<UnknownRecord>(s => api.getOptional<UnknownRecord>(`${path}&variant=augmented`, s), [api,path,refreshVersion], true);
  const valid = real.data?.dataset_id === selectedDatasetId && real.data?.variant === 'real_only' && aug.data?.dataset_id === selectedDatasetId && aug.data?.variant === 'augmented' && real.data?.target === aug.data?.target;
  const baseline = valid ? metricRows(real.data) : [];
  const enhanced = valid ? metricRows(aug.data) : [];
  const rows = baseline.flatMap(b => {
    const a = enhanced.find(x => x.model === b.model);
    if (!a || typeof b.rmse !== 'number' || typeof a.rmse !== 'number' || b.rmse <= 0) return [];
    return [{model:String(b.model), baseline:b.rmse, augmented:a.rmse, baselineMAE:b.mae, augmentedMAE:a.mae, baselineNASA:b.nasa_score, augmentedNASA:a.nasa_score, change:100*(a.rmse-b.rmse)/b.rmse}];
  });
  const fmt = (x:unknown) => typeof x === 'number' && Number.isFinite(x) ? x.toFixed(2) : '—';
  const error = real.error ?? aug.error;
  return <TFTPanel title="Diffusion augmentation study" subtitle={`${selectedDatasetId} · held-out test comparison`} source="GET /api/v1/metrics · real_only and augmented" explanation="Lower MAE, RMSE and NASA-style scores are better. Negative RMSE change indicates improvement. Results are preliminary until diffusion training and synthetic generation provenance are verified; a single run is not evidence of consistent improvement.">
    {real.loading || aug.loading ? <LoadingState label="Loading both experiments…" /> : error ? <ErrorState message={error.message} status={error.status} onRetry={()=>{real.refresh();aug.refresh()}}/> : rows.length!==4 ? <EmptyState title="Comparison unavailable" message="Both matching evaluation reports are required."/> : <>
      <div className="h-72"><ResponsiveContainer><BarChart data={rows}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="model" tick={{fontSize:11}}/><YAxis tick={{fontSize:11}}/><Tooltip/><Legend/><Bar name="Real only · RMSE" dataKey="baseline" fill="#173f5f"/><Bar name="Real + synthetic · RMSE" dataKey="augmented" fill="#0b8f87"/></BarChart></ResponsiveContainer></div>
      <div className="overflow-x-auto"><table className="w-full text-sm text-left"><thead><tr>{['Model','MAE real','MAE aug.','RMSE real','RMSE aug.','NASA real','NASA aug.','RMSE change'].map(h=><th className="p-3 text-slate-600" key={h}>{h}</th>)}</tr></thead><tbody>{rows.map(r=><tr key={r.model} className="border-t"><td className="p-3 font-medium">{r.model}</td>{[r.baselineMAE,r.augmentedMAE,r.baseline,r.augmented,r.baselineNASA,r.augmentedNASA].map((v,i)=><td key={i} className="p-3 tabular-nums">{fmt(v)}</td>)}<td className={`p-3 font-semibold ${r.change<0?'text-emerald-700':r.change>0?'text-red-700':'text-slate-600'}`}>{r.change>0?'+':''}{fmt(r.change)}%</td></tr>)}</tbody></table></div>
      <p className="mt-3 text-xs text-slate-500">MAE and RMSE are measured in cycles. All scores use capped RUL targets. Operator fleet classifications remain based on the real-only baseline.</p>
    </>}
  </TFTPanel>;
}
