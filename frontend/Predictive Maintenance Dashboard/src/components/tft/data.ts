import { TFT_SENSOR_ORDER, knownTFT, sensorInfo } from "../SensorReference";
import type { UnknownRecord } from "../../api/types";

export type ChartRow = UnknownRecord;

export function asRecord(value: unknown): UnknownRecord | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as UnknownRecord)
    : null;
}

export function firstRecord(source: unknown, keys: string[]): UnknownRecord | null {
  const root = asRecord(source);
  if (!root) return null;
  for (const key of keys) {
    const direct = asRecord(root[key]);
    if (direct) return direct;
  }
  for (const containerKey of ["data", "config", "results", "tft"]) {
    const container = asRecord(root[containerKey]);
    if (!container) continue;
    for (const key of keys) {
      const nested = asRecord(container[key]);
      if (nested) return nested;
    }
  }
  return null;
}

export function firstArray(source: unknown, keys: string[]): unknown[] {
  const root = asRecord(source);
  if (!root) return [];
  for (const key of keys) {
    if (Array.isArray(root[key])) return root[key] as unknown[];
  }
  for (const containerKey of ["data", "results", "history", "evaluation", "explainability"]) {
    const container = asRecord(root[containerKey]);
    if (!container) continue;
    for (const key of keys) {
      if (Array.isArray(container[key])) return container[key] as unknown[];
    }
  }
  return [];
}

export function numberValue(record: UnknownRecord, keys: string[]) {
  for (const key of keys) {
    const value = record[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return undefined;
}

export function stringValue(record: UnknownRecord, keys: string[]) {
  for (const key of keys) {
    const value = record[key];
    if (typeof value === "string" || typeof value === "number") return String(value);
  }
  return undefined;
}

function records(value: unknown[]) {
  return value.map(asRecord).filter((item): item is UnknownRecord => Boolean(item));
}

export function modelRecords(source: unknown) {
  return records(firstArray(source, ["models"]));
}

export function modelLabel(model: UnknownRecord, index: number) {
  return (
    stringValue(model, ["display_name", "name", "model_name", "model_id", "id", "version"]) ??
    `Backend model ${index + 1}`
  );
}

export function windowConfig(source: unknown, branch: "short" | "long") {
  const model = modelRecords(source).find(m => m.branch === branch);
  if (!model) return null;
  return { ...asRecord(model.config), ...asRecord(model.data), best_epoch: model.best_epoch };
}

export function branchTraining(source: unknown, branch: "short" | "long") {
  return asRecord(asRecord(asRecord(source)?.branches)?.[branch]);
}

export function branchExplanation(source: unknown, branch: "short" | "long") {
  return asRecord(asRecord(asRecord(source)?.explainability)?.[branch]);
}

export function trainingRows(source: unknown): ChartRow[] {
  const rows = records(
    firstArray(source, ["training_history", "history", "epochs", "loss_history"]),
  );
  return rows.flatMap((row, index) => {
    const epoch = numberValue(row, ["epoch", "step", "iteration"]) ?? index + 1;
    const train = numberValue(row, ["training_loss", "train_loss", "loss"]);
    const validation = numberValue(row, ["validation_loss", "val_loss"]);
    if (train === undefined && validation === undefined) return [];
    return [{ epoch, training_loss: train, validation_loss: validation }];
  });
}

export function metricRows(source: unknown): ChartRow[] {
  const test = asRecord(asRecord(source)?.test);
  if (!test) return [];
  return ([['short','Short TFT'],['long','Long TFT'],['average','Average'],['hybrid','Routed hybrid']] as const).flatMap(([key,model]) => {
    const row = asRecord(test[key]);
    if (!row) return [];
    const mae = numberValue(row, ['mae']);
    const rmse = numberValue(row, ['rmse']);
    const nasa_score = numberValue(row, ['nasa_score']);
    return mae === undefined || rmse === undefined || nasa_score === undefined ? [] : [{model,mae,rmse,nasa_score}];
  });
}

export function predictionRows(source: unknown): ChartRow[] {
  return records(
    firstArray(source, ["test_predictions", "predictions", "samples", "results"]),
  ).flatMap((row, index) => {
    const actual = numberValue(row, ["actual_rul", "actual", "target", "y_true"]);
    const predicted = numberValue(row, ["predicted_rul", "predicted", "prediction", "y_pred"]);
    if (actual === undefined && predicted === undefined) return [];
    return [
      {
        sample: numberValue(row, ["window_index"]) ?? index,
        actual_rul: actual,
        predicted_rul: predicted,
        short_rul: numberValue(row, ["short_rul"]),
        long_rul: numberValue(row, ["long_rul"]),
      },
    ];
  });
}

export function errorDistribution(source: unknown): ChartRow[] {
  const provided = records(
    firstArray(source, ["error_distribution", "error_histogram", "histogram", "bins"]),
  );
  const normalized = provided.flatMap((row) => {
    const count = numberValue(row, ["count", "frequency", "value"]);
    const bin = stringValue(row, ["bin", "range", "label", "error"]);
    return count !== undefined && bin !== undefined ? [{ bin, count }] : [];
  });
  if (normalized.length) return normalized;
  const errors = predictionRows(source).flatMap((row) =>
    typeof row.actual_rul === "number" && typeof row.predicted_rul === "number"
      ? [row.predicted_rul - row.actual_rul]
      : [],
  );
  if (!errors.length) return [];
  const min = Math.min(...errors);
  const max = Math.max(...errors);
  const width =
    max === min ? 1 : (max - min) / Math.min(10, Math.max(4, Math.ceil(Math.sqrt(errors.length))));
  const binCount = max === min ? 1 : Math.ceil((max - min) / width);
  return Array.from({ length: binCount }, (_, index) => {
    const start = min + index * width;
    const end = index === binCount - 1 ? max : start + width;
    const count = errors.filter(
      (error) => error >= start && (index === binCount - 1 ? error <= end : error < end),
    ).length;
    return { bin: `${start.toFixed(1)} to ${end.toFixed(1)}`, count };
  });
}

// The saved backend exposes numeric vectors in model-input order.
// Use feature indices rather than infer raw sensor names from the vector alone.
export function importanceRows(source: unknown, datasetId?: string) {
  const values = asRecord(source)?.sensor_weights;
  return Array.isArray(values) ? values.flatMap((weight, i) =>
    typeof weight === 'number' && Number.isFinite(weight) ? [{ name: knownTFT(datasetId) && values.length === TFT_SENSOR_ORDER.length ? `${TFT_SENSOR_ORDER[i]} · ${sensorInfo(TFT_SENSOR_ORDER[i],datasetId)?.symbol ?? ""}` : `Feature ${i + 1}`, weight }] : []
  ).sort((a,b) => b.weight-a.weight) : [];
}
export function attentionRows(source: unknown) {
  const values = asRecord(source)?.temporal_attention;
  return Array.isArray(values) ? values.flatMap((weight, i) =>
    typeof weight === 'number' && Number.isFinite(weight) ? [{ name: i + 1, weight }] : []
  ) : [];
}
