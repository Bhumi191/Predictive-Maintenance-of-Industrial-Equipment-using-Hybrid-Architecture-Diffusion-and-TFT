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
import { trainingRows } from "./data";
import { ChartUnavailable, TFTPanel } from "./TFTPanel";

export function TrainingLossChart({ training, branch }: { training: UnknownRecord | null; branch: string }) {
  const data = trainingRows(training);
  return (
    <TFTPanel
      title={`${branch}: training and validation loss`}
      subtitle="Loss by training epoch"
      explanation="Training loss describes fit on examples used for learning; validation loss describes performance on held-out examples. A widening gap can indicate overfitting, but interpretation depends on the backend's documented loss function."
      source="GET /api/v1/tft/training"
    >
      {data.length ? (
        <div className="h-80" aria-label="Training and validation loss line chart">
          <ResponsiveContainer>
            <LineChart data={data} margin={{ left: 8, right: 16, top: 8, bottom: 8 }}>
              <CartesianGrid stroke="#edf1f4" vertical={false} />
              <XAxis
                dataKey="epoch"
                label={{ value: "Epoch", position: "insideBottom", offset: -3 }}
                tick={{ fontSize: 10 }}
                height={42}
              />
              <YAxis
                label={{
                  value: "MSE (scaled RUL)",
                  angle: -90,
                  position: "insideLeft",
                }}
                tick={{ fontSize: 10 }}
                width={58}
              />
              <Tooltip />
              <Legend verticalAlign="top" height={32} />
              <Line
                name="Training loss"
                dataKey="training_loss"
                type="monotone"
                stroke="#0b8f87"
                strokeWidth={2}
                dot={false}
                connectNulls
              />
              <Line
                name="Validation loss"
                dataKey="validation_loss"
                type="monotone"
                stroke="#173f5f"
                strokeWidth={2}
                dot={false}
                connectNulls
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <ChartUnavailable message="No recognizable epoch, training-loss and validation-loss series was returned." />
      )}
    </TFTPanel>
  );
}
