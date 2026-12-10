import { useState } from 'react'
import { useApi } from '../api/context'

// C-MAPSS output definitions: https://pmc.ncbi.nlm.nih.gov/articles/PMC7038523/
// FD001 notebook cells 2 and 6; FD002 notebook cells 4 and 6 establish the feature order.
export const TFT_SENSOR_ORDER = ['s2','s3','s4','s7','s8','s9','s11','s12','s13','s14','s15','s17','s20','s21'] as const
const definitions = [
 ['T2','Fan inlet temperature','°R','Temperature of the air entering the fan.'],
 ['T24','Low-pressure compressor outlet temperature','°R','Temperature of air after the first compression stage.'],
 ['T30','High-pressure compressor outlet temperature','°R','Temperature of compressed air before combustion.'],
 ['T50','Low-pressure turbine outlet temperature','°R','Temperature of the gas leaving the low-pressure turbine.'],
 ['P2','Fan inlet pressure','psia','Air pressure entering the fan.'],
 ['P15','Bypass duct pressure','psia','Pressure in the air passage that bypasses the engine core.'],
 ['P30','High-pressure compressor total outlet pressure','psia','Total pressure of air leaving the high-pressure compressor.'],
 ['Nf','Actual fan speed','rpm','Rotational speed of the fan.'],
 ['Nc','Actual core speed','rpm','Rotational speed of the engine core shaft.'],
 ['epr','Engine pressure ratio','Ratio','Ratio of turbine outlet pressure to fan inlet pressure.'],
 ['Ps30','High-pressure compressor static outlet pressure','psia','Static pressure of compressed air leaving the high-pressure compressor.'],
 ['phi','Fuel flow to static pressure ratio','pps/psi','Fuel flow relative to compressor outlet static pressure.'],
 ['NRf','Corrected fan speed','rpm','Fan speed adjusted for reference operating conditions.'],
 ['NRc','Corrected core speed','rpm','Core speed adjusted for reference operating conditions.'],
 ['BPR','Bypass ratio','Ratio','Ratio of bypass airflow to core airflow.'],
 ['farB','Burner fuel-to-air ratio','Ratio','Fuel quantity relative to air entering the burner.'],
 ['htBleed','Bleed air enthalpy','Not specified','Thermal energy associated with extracted compressor air.'],
 ['Nf_dmd','Demanded fan speed','rpm','Fan speed requested by the engine controller.'],
 ['PCNfR_dmd','Demanded corrected fan speed','Dataset convention','Controller demand for corrected fan speed.'],
 ['W31','High-pressure turbine cooling airflow','lbm/s','Air supplied to cool high-pressure turbine components.'],
 ['W32','Low-pressure turbine cooling airflow','lbm/s','Air supplied to cool low-pressure turbine components.'],
] as const
export const SENSOR_REFERENCE = definitions.map(([symbol,name,unit,description],i)=>({id:`s${i+1}`,symbol,name,unit,description}))
const cmapps = (id:unknown) => typeof id === 'string' && /^FD00[1-4]$/.test(id)
export const knownTFT = (id:unknown) => id === 'FD001' || id === 'FD002'
export function sensorInfo(id: string, datasetId: unknown) {
  return cmapps(datasetId) ? SENSOR_REFERENCE.find(s=>s.id===id.toLowerCase()) : undefined
}
export function sensorLabel(id:string,datasetId:unknown) {
  const s=sensorInfo(id,datasetId)
  return s ? `${s.id} · ${s.name}` : id
}
export function sensorTip(id:string,datasetId:unknown) {
  const s=sensorInfo(id,datasetId)
  return s ? `${s.symbol} · ${s.unit}. ${s.description}` : id
}
export function labeledReadings(value:unknown,datasetId:unknown) {
  if (!value || typeof value!=='object' || Array.isArray(value)) return {}
  return Object.fromEntries(Object.entries(value).map(([id,v])=>{
    const s=sensorInfo(id,datasetId)
    return [s ? `${id} · ${s.name} (${s.unit})` : id,v]
  }))
}
export function SensorReference({selectedOnly=false}: {selectedOnly?:boolean}) {
  const {selectedDatasetId} = useApi()
  const [query,setQuery]=useState('')
  const [showSelected,setShowSelected]=useState(selectedOnly)
  if(!cmapps(selectedDatasetId)) return null
  const hasModel=knownTFT(selectedDatasetId)
  const rows=SENSOR_REFERENCE.filter(s=>{
    const selected=TFT_SENSOR_ORDER.some(id=>id===s.id)
    return (!hasModel || !showSelected || selected) && `${s.id} ${s.symbol} ${s.name} ${s.description}`.toLowerCase().includes(query.toLowerCase().trim())
  })
  return <details className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm" open={selectedOnly || undefined}>
    <summary className="cursor-pointer font-display text-base font-bold text-slate-800">Sensor reference guide · NASA C-MAPSS</summary>
    <p className="mt-3 text-sm leading-6 text-slate-500">Physical meaning and raw measurement units for the 21 C-MAPSS channels. Model inputs are normalised and do not retain these physical units.</p>
    <div className="my-4 flex flex-wrap items-center gap-3"><input className="min-w-48 flex-1 rounded-xl border border-slate-200 px-3 py-2 text-sm" aria-label="Search sensor descriptions" placeholder="Search sensor, symbol or measurement…" value={query} onChange={e=>setQuery(e.target.value)}/>{hasModel && <label className="flex items-center gap-2 text-sm text-slate-600"><input type="checkbox" checked={showSelected} onChange={e=>setShowSelected(e.target.checked)}/> TFT inputs only</label>}</div>
    <div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead className="bg-slate-50 text-slate-600"><tr>{['Sensor','Symbol','Physical measurement','Raw unit','Meaning',...(hasModel?['Model input']:[])].map(h=><th key={h} className="p-3 font-semibold">{h}</th>)}</tr></thead><tbody>{rows.map(s=>{const i=TFT_SENSOR_ORDER.findIndex(id=>id===s.id);return <tr key={s.id} className="border-t border-slate-100"><td className="p-3 font-bold text-teal-700">{s.id}</td><td className="p-3">{s.symbol}</td><td className="p-3 font-medium">{s.name}</td><td className="p-3 whitespace-nowrap">{s.unit}</td><td className="p-3 text-slate-600">{s.description}</td>{hasModel&&<td className="p-3 whitespace-nowrap text-slate-600">{i>=0?`Feature ${i+1}`:'Not used'}</td>}</tr>})}</tbody></table></div>
    {!rows.length&&<p className="p-3 text-sm text-slate-500">No matching sensors.</p>}
    {hasModel&&<p className="mt-3 text-xs leading-5 text-slate-500">The 14-feature order is taken from the FD001 and FD002 preprocessing notebooks. FD001 uses a variability-based selection; FD002 explicitly reuses the same list. Excluded sensors are not necessarily constant under every operating condition.</p>}
    <p className="mt-2 text-xs text-slate-500">Reference: <a className="text-teal-700 underline" href="https://pmc.ncbi.nlm.nih.gov/articles/PMC7038523/" target="_blank" rel="noreferrer">C-MAPSS sensor feature definitions</a>. °R = Rankine; psia = absolute pressure; lbm/s = pounds mass per second.</p>
  </details>
}
