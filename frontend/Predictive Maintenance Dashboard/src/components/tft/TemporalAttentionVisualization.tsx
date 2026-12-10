import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { UnknownRecord } from "../../api/types";
import { attentionRows } from "./data";
import { ChartUnavailable, TFTPanel } from "./TFTPanel";

export function TemporalAttentionVisualization({
  explainability, branch,
}: {
  explainability: UnknownRecord | null;
  branch: string;
}) {
  const data = attentionRows(explainability);
  return (
    <TFTPanel
      title={`${branch}: temporal attention`}
      subtitle="Attention across relative window positions"
      explanation="Higher attention means the model assigned more weight to that time position for the reported prediction. Attention is an internal model signal; it is not proof that a cycle caused the predicted outcome."
      source="GET /api/v1/tft/explainability"
    >
      {data.length ? (
        <div className="h-80" aria-label="Temporal attention weight area chart">
          <ResponsiveContainer>
            <AreaChart data={data} margin={{ left: 8, right: 16, top: 8, bottom: 8 }}>
              <defs>
                <linearGradient id="attention-fill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#0b8f87" stopOpacity={0.35} />
                  <stop offset="95%" stopColor="#0b8f87" stopOpacity={0.03} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="#edf1f4" vertical={false} />
              <XAxis
                dataKey="name"
                label={{ value: "Cycle or temporal lag", position: "insideBottom", offset: -3 }}
                tick={{ fontSize: 10 }}
                height={42}
              />
              <YAxis
                label={{ value: "Attention weight", angle: -90, position: "insideLeft" }}
                tick={{ fontSize: 10 }}
                width={56}
              />
              <Tooltip />
              <Area
                name="Attention weight"
                dataKey="weight"
                type="monotone"
                stroke="#0b8f87"
                strokeWidth={2}
                fill="url(#attention-fill)"
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <ChartUnavailable message="No recognizable cycle-level or lag-level attention weights were returned." />
      )}
    </TFTPanel>
  );
}
