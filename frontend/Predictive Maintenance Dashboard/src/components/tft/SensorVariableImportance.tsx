import { useApi } from "../../api/context";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { UnknownRecord } from "../../api/types";
import { importanceRows } from "./data";
import { ChartUnavailable, TFTPanel } from "./TFTPanel";

export function SensorVariableImportance({
  explainability, branch,
}: {
  explainability: UnknownRecord | null;
  branch: string;
}) {
  const { selectedDatasetId } = useApi();
  const data = importanceRows(explainability, selectedDatasetId);
  return (
    <TFTPanel
      title={`${branch}: sensor variable importance`}
      subtitle="Variable-selection weights · model feature order"
      explanation="Larger weights show which returned inputs the model emphasized for this result or aggregation. They describe model behaviour, not causal sensor influence, physical failure mechanisms or intervention effects."
      source="GET /api/v1/tft/explainability"
    >
      {data.length ? (
        <div className="h-96" aria-label="Sensor variable selection importance bar chart">
          <ResponsiveContainer>
            <BarChart data={data.slice(0, 20)} layout="vertical" margin={{ left: 16, right: 20 }}>
              <CartesianGrid stroke="#edf1f4" horizontal={false} />
              <XAxis
                type="number"
                label={{
                  value: "Selection weight (backend-defined)",
                  position: "insideBottom",
                  offset: -2,
                }}
                tick={{ fontSize: 10 }}
                height={38}
              />
              <YAxis type="category" dataKey="name" width={115} tick={{ fontSize: 10 }} />
              <Tooltip />
              <Bar
                name="Variable-selection weight"
                dataKey="weight"
                fill="#0b8f87"
                radius={[0, 4, 4, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <ChartUnavailable message="No recognizable sensor or feature importance weights were returned." />
      )}
    </TFTPanel>
  );
}
