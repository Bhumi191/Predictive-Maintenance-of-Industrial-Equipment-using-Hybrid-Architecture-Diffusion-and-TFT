import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { UnknownRecord } from "../../api/types";
import { metricRows } from "./data";
import { ChartUnavailable, TFTPanel } from "./TFTPanel";

export function ModelPerformanceComparison({ metrics }: { metrics: UnknownRecord | null }) {
  const data = metricRows(metrics);
  return (
    <TFTPanel
      title="Model performance comparison"
      subtitle="Test metrics · capped RUL · all four strategies"
      explanation="MAE is the average absolute RUL error; RMSE gives larger errors more influence. Lower values usually indicate closer predictions. NASA score uses an asymmetric penalty and should be compared only when the backend uses the same scoring definition."
      source="GET /api/v1/metrics"
    >
      {data.length ? (
        <>
        <div className="h-80" aria-label="Model error metric comparison bar chart">
          <ResponsiveContainer>
            <BarChart data={data} margin={{ left: 6, right: 12, bottom: 24 }}>
              <CartesianGrid stroke="#edf1f4" vertical={false} />
              <XAxis
                dataKey="model"
                tick={{ fontSize: 10 }}
                interval={0}
                angle={-8}
                textAnchor="end"
                height={58}
              />
              <YAxis
                label={{ value: "Error (cycles)", angle: -90, position: "insideLeft" }}
                tick={{ fontSize: 10 }}
                width={56}
              />
              <Tooltip />
              <Legend verticalAlign="top" height={32} />
              <Bar name="MAE (cycles)" dataKey="mae" fill="#0b8f87" radius={[4, 4, 0, 0]} />
              <Bar name="RMSE (cycles)" dataKey="rmse" fill="#173f5f" radius={[4, 4, 0, 0]} />

            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="overflow-x-auto mt-4"><table className="w-full text-sm text-left"><thead><tr>{['Model','MAE (cycles)','RMSE (cycles)','NASA score (capped)'].map(h=><th key={h} className="p-2 text-slate-600">{h}</th>)}</tr></thead><tbody>{data.map(row=><tr key={String(row.model)} className="border-t">{['model','mae','rmse','nasa_score'].map(k=><td key={k} className="p-2 tabular-nums">{typeof row[k] === 'number' ? (row[k] as number).toFixed(2) : String(row[k] ?? 'Unavailable')}</td>)}</tr>)}</tbody></table></div>
        </>
      ) : (
        <ChartUnavailable message="The metrics response did not contain recognizable MAE, RMSE or NASA score values for any model branch." />
      )}
    </TFTPanel>
  );
}
