import { useState } from 'react'
import { Select } from './ui'

type Option = { value: string; label: string }

export function EnginePicker({ options, value, onChange, disabled = false }: {
  options: Option[]; value: string; onChange: (value: string) => void; disabled?: boolean
}) {
  const [query, setQuery] = useState('')
  const sorted = [...options].sort((a,b) => a.label.localeCompare(b.label, undefined, {numeric:true, sensitivity:'base'}) || a.value.localeCompare(b.value, undefined, {numeric:true}))
  const term = query.trim().toLowerCase()
  const matches = sorted.filter(o => {
    const text = `${o.label} ${o.value}`.toLowerCase()
    const numericMatch = /^\d+$/.test(term) && /\d+$/.test(o.value) && Number(o.value.match(/\d+$/)?.[0]) === Number(term)
    return !term || text.includes(term) || numericMatch
  })
  // Preserve the controlled selection even when it doesn't match the search.
  const visible = sorted.filter(o => o.value === value || matches.includes(o))
  return <div className="min-w-0 space-y-2">
    <input type="search" value={query} onChange={e=>setQuery(e.target.value)} disabled={disabled} aria-label="Search equipment by engine number" placeholder="Search engine ID…" className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 text-sm text-slate-700 placeholder:text-slate-400 focus:border-teal-500 focus:outline-none focus:ring-2 focus:ring-teal-100" />
    <Select className="w-full" aria-label="Select equipment" value={value} disabled={disabled} onChange={e=>{onChange(e.target.value);setQuery('')}}>
      <option value="">{term && !matches.length ? 'No matching equipment' : 'Select equipment…'}</option>
      {visible.map(o=><option key={o.value} value={o.value}>{o.label}</option>)}
    </Select>
  </div>
}
