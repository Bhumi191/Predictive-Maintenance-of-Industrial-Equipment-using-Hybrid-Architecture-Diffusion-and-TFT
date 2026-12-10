import type { ReactNode, SelectHTMLAttributes } from 'react'
import { AlertTriangle, ChevronDown, Database, Info, RefreshCw, WifiOff } from 'lucide-react'

export function Card({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <div className={`rounded-2xl border border-slate-200/80 bg-white shadow-[0_2px_12px_rgba(24,58,80,.045)] ${className}`}>{children}</div>
}

export function Badge({ children, tone = 'teal' }: { children: ReactNode; tone?: 'teal' | 'green' | 'amber' | 'red' | 'grey' | 'blue' }) {
  const styles = {
    teal: 'bg-teal-50 text-teal-700 ring-teal-200', green: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
    amber: 'bg-amber-50 text-amber-700 ring-amber-200', red: 'bg-red-50 text-red-700 ring-red-200',
    grey: 'bg-slate-100 text-slate-600 ring-slate-200', blue: 'bg-blue-50 text-blue-700 ring-blue-200',
  }
  return <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold ring-1 ring-inset ${styles[tone]}`}>{children}</span>
}

export function Button({ children, onClick, variant = 'primary', disabled, type = 'button' }: { children: ReactNode; onClick?: () => void; variant?: 'primary' | 'secondary' | 'ghost' | 'danger'; disabled?: boolean; type?: 'button' | 'submit' }) {
  const style = variant === 'primary' ? 'bg-[#153d5d] text-white hover:bg-[#0d304c]' : variant === 'danger' ? 'bg-red-600 text-white hover:bg-red-700' : variant === 'secondary' ? 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-50' : 'text-teal-700 hover:bg-teal-50'
  return <button type={type} disabled={disabled} onClick={onClick} className={`inline-flex h-10 items-center justify-center gap-2 rounded-xl px-4 text-sm font-semibold transition disabled:cursor-not-allowed disabled:opacity-50 ${style}`}>{children}</button>
}

export function Select({ children, className = '', ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return <div className={`relative ${className}`}><select {...props} className="h-10 w-full appearance-none rounded-xl border border-slate-200 bg-white pl-3 pr-9 text-sm font-medium text-slate-700 shadow-sm focus:border-teal-500 focus:ring-2 focus:ring-teal-100">{children}</select><ChevronDown className="pointer-events-none absolute right-3 top-3 h-4 w-4 text-slate-400" /></div>
}

export function SectionTitle({ title, subtitle, action }: { title: string; subtitle?: string; action?: ReactNode }) {
  return <div className="mb-5 flex items-start justify-between gap-3"><div><h2 className="font-display text-[17px] font-bold tracking-tight text-slate-800">{title}</h2>{subtitle && <p className="mt-1 text-xs leading-5 text-slate-500">{subtitle}</p>}</div>{action}</div>
}

export function LoadingState({ label = 'Loading data…', rows = 3 }: { label?: string; rows?: number }) {
  return <div aria-live="polite" className="space-y-3"><p className="text-xs font-medium text-slate-400">{label}</p>{Array.from({ length: rows }, (_, index) => <div key={index} className="h-12 animate-pulse rounded-xl bg-slate-100" />)}</div>
}

export function EmptyState({ title, message, icon = 'data', action }: { title: string; message: string; icon?: 'data' | 'connection'; action?: ReactNode }) {
  const Icon = icon === 'connection' ? WifiOff : Database
  return <div className="flex min-h-48 flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/60 p-6 text-center"><Icon className="mb-3 h-7 w-7 text-slate-300" /><p className="font-semibold text-slate-600">{title}</p><p className="mt-1 max-w-md text-xs leading-5 text-slate-400">{message}</p>{action && <div className="mt-4">{action}</div>}</div>
}

export function ErrorState({ message, status, onRetry }: { message: string; status?: number; onRetry?: () => void }) {
  return <div role="alert" className="rounded-xl border border-red-200 bg-red-50 p-4"><div className="flex gap-3"><AlertTriangle className="h-5 w-5 shrink-0 text-red-600" /><div><p className="text-sm font-bold text-red-800">{status ? `Request failed (${status})` : 'Data could not be loaded'}</p><p className="mt-1 text-xs leading-5 text-red-700">{message}</p>{onRetry && <button onClick={onRetry} className="mt-3 inline-flex items-center gap-1.5 text-xs font-bold text-red-800"><RefreshCw className="h-3.5 w-3.5" />Retry</button>}</div></div></div>
}

export function InfoTip({ text }: { text: string }) {
  return <span title={text} tabIndex={0} className="inline-flex cursor-help text-slate-400"><Info className="h-3.5 w-3.5" /></span>
}

export function DynamicFields({ value, exclude = [] }: { value: Record<string, unknown>; exclude?: string[] }) {
  const entries = Object.entries(value).filter(([key, item]) => !exclude.includes(key) && item !== undefined && item !== null && typeof item !== 'object')
  if (!entries.length) return <p className="text-xs text-slate-400">No additional configuration fields were returned.</p>
  return <dl className="grid gap-3 sm:grid-cols-2">{entries.map(([key, item]) => <div key={key} className="rounded-xl bg-slate-50 p-3"><dt className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">{key.replace(/_/g, ' ')}</dt><dd className="mt-1 break-words text-xs font-semibold text-slate-700">{String(item)}</dd></div>)}</dl>
}
