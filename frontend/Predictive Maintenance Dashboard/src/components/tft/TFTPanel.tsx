import type { ReactNode } from "react";
import { Database, Info } from "lucide-react";
import { Card, EmptyState, SectionTitle } from "../ui";

export function TFTPanel({
  title,
  subtitle,
  explanation,
  source,
  children,
}: {
  title: string;
  subtitle: string;
  explanation: string;
  source: string;
  children: ReactNode;
}) {
  return (
    <Card className="p-5">
      <SectionTitle title={title} subtitle={subtitle} />
      {children}
      <div className="mt-4 rounded-xl border border-blue-100 bg-blue-50/70 p-3 text-xs leading-5 text-blue-900">
        <div className="flex gap-2">
          <Info className="mt-0.5 h-4 w-4 shrink-0" />
          <p>{explanation}</p>
        </div>
      </div>
      <p className="mt-3 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
        <Database className="h-3 w-3" /> Source: {source}
      </p>
    </Card>
  );
}

export function ChartUnavailable({ message }: { message: string }) {
  return <EmptyState title="Result unavailable" message={message} />;
}

export function RawBackendDetails({
  values,
}: {
  values: Array<{ label: string; value: unknown }>;
}) {
  const available = values.filter((item) => item.value !== null && item.value !== undefined);
  if (!available.length) return null;
  return (
    <details className="rounded-2xl border border-slate-200 bg-white p-5">
      <summary className="cursor-pointer text-sm font-bold text-slate-700">
        Technical details and raw backend responses
      </summary>
      <p className="mt-2 text-xs leading-5 text-slate-500">
        These responses are shown without inventing missing fields, so researchers can verify the
        exact payload used by this page.
      </p>
      <div className="mt-4 space-y-4">
        {available.map((item) => (
          <div key={item.label}>
            <p className="mb-2 text-xs font-bold text-slate-600">{item.label}</p>
            <pre className="max-h-80 overflow-auto rounded-xl bg-slate-950 p-4 text-[10px] leading-5 text-slate-200">
              {JSON.stringify(item.value, null, 2)}
            </pre>
          </div>
        ))}
      </div>
    </details>
  );
}
