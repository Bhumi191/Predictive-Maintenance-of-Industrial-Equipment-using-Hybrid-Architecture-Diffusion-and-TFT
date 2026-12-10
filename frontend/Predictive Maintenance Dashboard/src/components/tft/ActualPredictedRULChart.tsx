import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { UnknownRecord } from "../../api/types";
import { predictionRows } from "./data";
import { ChartUnavailable, TFTPanel } from "./TFTPanel";

export function ActualPredictedRULChart({ metrics }: { metrics: UnknownRecord | null }) {
  const data = predictionRows(metrics);
  return (
    <TFTPanel
      title="Actual versus predicted RUL"
      subtitle="Held-out test windows · actual RUL capped at 125"
      explanation="Closer traces indicate closer estimates for these returned test observations. Actual RUL is a label used for evaluation and is never substituted for a missing prediction."
      source="GET /api/v1/metrics · backend test predictions"
    >
      {data.length ? (
        <div className="h-80" aria-label="Actual and predicted remaining useful life line chart">
          <ResponsiveContainer>
            <LineChart data={data} margin={{ left: 10, right: 16, top: 8, bottom: 8 }}>
              <CartesianGrid stroke="#edf1f4" vertical={false} />
              <XAxis
                dataKey="sample"
                label={{ value: "Test window index (zero-based)", position: "insideBottom", offset: -3 }}
                tick={{ fontSize: 10 }}
                height={42}
              />
              <YAxis
                label={{ value: "RUL (operating cycles)", angle: -90, position: "insideLeft" }}
                tick={{ fontSize: 10 }}
                width={62}
              />
              <Tooltip />
              <Legend verticalAlign="top" height={32} />
              <Line
                name="Actual capped RUL"
                dataKey="actual_rul"
                stroke="#64748b"
                strokeWidth={2}
                dot={false}
                connectNulls
              />
              <Line
                name="Routed hybrid RUL"
                dataKey="predicted_rul"
                stroke="#0b8f87"
                strokeWidth={2}
                dot={false}
                connectNulls
              />
              <Line name="Short TFT" dataKey="short_rul" stroke="#d89a2b" strokeWidth={1.5} dot={false} />
              <Line name="Long TFT" dataKey="long_rul" stroke="#173f5f" strokeWidth={1.5} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <ChartUnavailable message="No paired actual and predicted test RUL values were returned by the metrics endpoint." />
      )}
    </TFTPanel>
  );
}
