import { CheckCircle2, Cpu, XCircle } from "lucide-react";
import type { UnknownRecord } from "../../api/types";
import { Badge, Card, DynamicFields, EmptyState, LoadingState, SectionTitle } from "../ui";
import { modelLabel, modelRecords } from "./data";

export function TFTModelAvailability({
  models,
  config,
  loading,
}: {
  models: UnknownRecord | null;
  config: UnknownRecord | null;
  loading: boolean;
}) {
  const available = modelRecords(models);
  return (
    <Card className="p-5">
      <SectionTitle
        title="TFT availability and configuration"
        subtitle="Model names, versions and parameters are read from the connected backend."
      />
      {loading ? (
        <LoadingState label="Checking model and TFT configuration endpoints…" />
      ) : available.length ? (
        <div className="grid gap-3 md:grid-cols-3">
          {available.map((model, index) => (
            <div
              key={`${modelLabel(model, index)}-${index}`}
              className="rounded-xl border border-slate-200 p-4"
            >
              <div className="flex items-center justify-between gap-2">
                <Cpu className="h-5 w-5 text-teal-700" />
                <Badge tone="green">
                  <CheckCircle2 className="h-3 w-3" />
                  Backend listed
                </Badge>
              </div>
              <p className="mt-3 text-sm font-bold text-slate-800">{modelLabel(model, index)}</p>
              <div className="mt-3">
                <DynamicFields value={model} exclude={["display_name", "name", "model_name"]} />
              </div>
            </div>
          ))}
        </div>
      ) : (
        <EmptyState
          title="No trained TFT model advertised"
          message="GET /api/v1/models did not return a recognizable model list. This page will not imply that a model is available."
        />
      )}
      <div className="mt-4 flex items-start gap-2 rounded-xl bg-slate-50 p-3 text-xs leading-5 text-slate-500">
        {config ? (
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
        ) : (
          <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
        )}
        <p>
          {config
            ? "The backend returned TFT configuration metadata. Expand technical details below to inspect the complete response."
            : "TFT configuration is unavailable until GET /api/v1/tft/config is implemented."}
        </p>
      </div>
    </Card>
  );
}
