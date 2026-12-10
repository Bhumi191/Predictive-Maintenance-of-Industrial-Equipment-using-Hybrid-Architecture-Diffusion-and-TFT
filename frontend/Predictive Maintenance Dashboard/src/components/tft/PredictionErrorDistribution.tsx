import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { UnknownRecord } from "../../api/types";
import { errorDistribution } from "./data";
import { ChartUnavailable, TFTPanel } from "./TFTPanel";

export function PredictionErrorDistribution({ metrics }: { metrics: UnknownRecord | null }) {
  const data = errorDistribution(metrics);
  return (
    <TFTPanel
      title="Prediction error distribution"
      subtitle="Routed hybrid RUL minus capped actual RUL"
      explanation="Values near zero indicate smaller errors. Positive values mean overestimation and negative values mean underestimation. If the backend does not provide bins, this view groups only its returned paired predictions."
      source="GET /api/v1/metrics · error statistics or test predictions"
    >
      {data.length ? (
        <div className="h-80" aria-label="Prediction error distribution histogram">
          <ResponsiveContainer>
            <BarChart data={data} margin={{ left: 8, right: 12, bottom: 22 }}>
              <CartesianGrid stroke="#edf1f4" vertical={false} />
              <XAxis
                dataKey="bin"
                label={{
                  value: "Prediction error (operating cycles)",
                  position: "insideBottom",
                  offset: -10,
                }}
                tick={{ fontSize: 9 }}
                height={55}
              />
              <YAxis
                allowDecimals={false}
                label={{ value: "Observation count", angle: -90, position: "insideLeft" }}
                tick={{ fontSize: 10 }}
                width={58}
              />
              <Tooltip />
              <Bar name="Observations" dataKey="count" fill="#0b8f87" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <ChartUnavailable message="No backend error distribution or paired test predictions are available." />
      )}
    </TFTPanel>
  );
}
