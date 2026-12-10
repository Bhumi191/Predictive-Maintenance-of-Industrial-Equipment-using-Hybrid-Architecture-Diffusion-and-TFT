import { useState } from "react";
import { AugmentationComparison } from "./AugmentationComparison";
import { Info } from "lucide-react";
import type { UnknownRecord } from "../../api/types";
import { useApi } from "../../api/context";
import { plannedEndpoints } from "../../api/endpoints";
import { useResource } from "../../hooks/useResource";
import { EmptyState, ErrorState, LoadingState, Card, Select } from "../ui";
import { ActualPredictedRULChart } from "./ActualPredictedRULChart";
import { LongWindowTFTAnalysis } from "./LongWindowTFTAnalysis";
import { ModelPerformanceComparison } from "./ModelPerformanceComparison";
import { PredictionErrorDistribution } from "./PredictionErrorDistribution";
import { PredictionFusionExplanation } from "./PredictionFusionExplanation";
import { SensorVariableImportance } from "./SensorVariableImportance";
import { ShortWindowTFTAnalysis } from "./ShortWindowTFTAnalysis";
import { RawBackendDetails } from "./TFTPanel";
import { TFTModelAvailability } from "./TFTModelAvailability";
import { TemporalAttentionVisualization } from "./TemporalAttentionVisualization";
import { TrainingLossChart } from "./TrainingLossChart";

import { branchTraining, branchExplanation } from "./data";

type Variant = "real_only" | "augmented";
function useTFTResource(path: string, variant: Variant) {
  const { api, selectedDatasetId, refreshVersion } = useApi();
  const query = selectedDatasetId
    ? `${path}?dataset_id=${encodeURIComponent(selectedDatasetId)}&variant=${variant}`
    : path;
  return useResource<UnknownRecord>(
    (signal) => api.getOptional<UnknownRecord>(query, signal),
    [api, query, refreshVersion],
    ["FD001", "FD002"].includes(selectedDatasetId),
  );
}

export function TFTResearchPage() {
  const { selectedDatasetId, baseUrl, refreshVersion } = useApi();
  const [variant,setVariant] = useState<Variant>("real_only");
  if (!["FD001", "FD002"].includes(selectedDatasetId)) return <EmptyState title="TFT unavailable" message="Select FD001 or FD002. Other datasets have not been trained." />;
  return <div className="space-y-5"><Card className="p-5"><label className="block text-sm font-bold text-slate-700">Training experiment</label><Select className="mt-2" value={variant} onChange={e=>setVariant(e.target.value as Variant)}><option value="real_only">Real-only baseline</option><option value="augmented">Diffusion-augmented TFT</option></Select></Card><AugmentationComparison key={`${baseUrl}-${selectedDatasetId}-${refreshVersion}`} /><ResearchBody key={`${baseUrl}-${selectedDatasetId}-${refreshVersion}-${variant}`} variant={variant}/></div>;
}

function ResearchBody({variant}: {variant: Variant}) {
  const models = useTFTResource(plannedEndpoints.models, variant);
  const config = useTFTResource(plannedEndpoints.tftConfig, variant);
  const training = useTFTResource(plannedEndpoints.tftTraining, variant);
  const metrics = useTFTResource(plannedEndpoints.metrics, variant);
  const explainability = useTFTResource(plannedEndpoints.tftExplainability, variant);
  const resources = [models, config, training, metrics, explainability];
  const actionableErrors = resources.filter(
    (resource) => resource.error && resource.error.status !== 404,
  );
  const loading = resources.some((resource) => resource.loading);

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-blue-200 bg-blue-50 p-4 text-xs leading-5 text-blue-900">
        <div className="flex gap-2">
          <Info className="mt-0.5 h-4 w-4 shrink-0" />
          <p>
            <strong>Dual-window TFT research:</strong> {variant === "real_only" ? "Real-only baseline" : "Diffusion-augmented TFT (preliminary)"} · held-out test metrics use RUL capped at 125 cycles. All plotted values come from the backend.
          </p>
        </div>
      </div>
      {loading && <LoadingState label="Checking TFT research endpoints…" rows={4} />}
      {actionableErrors.map((resource, index) => (
        <ErrorState
          key={index}
          message={resource.error!.message}
          status={resource.error!.status}
          onRetry={resource.refresh}
        />
      ))}
      <TFTModelAvailability
        models={models.data}
        config={config.data}
        loading={models.loading || config.loading}
      />
      <div className="grid gap-5 xl:grid-cols-2">
        <ShortWindowTFTAnalysis config={config.data} />
        <LongWindowTFTAnalysis config={config.data} />
      </div>
      <div className="grid gap-5 xl:grid-cols-2">
        <TrainingLossChart training={branchTraining(training.data, "short")} branch="Short-window TFT" />
        <TrainingLossChart training={branchTraining(training.data, "long")} branch="Long-window TFT" />
      </div>
      <ModelPerformanceComparison metrics={metrics.data} />
      <div className="grid gap-5 xl:grid-cols-2">
        <ActualPredictedRULChart metrics={metrics.data} />
        <PredictionErrorDistribution metrics={metrics.data} />
      </div>
      <div className="grid gap-5 xl:grid-cols-2">
        <SensorVariableImportance explainability={branchExplanation(explainability.data, "short")} branch="Short-window TFT" />
        <SensorVariableImportance explainability={branchExplanation(explainability.data, "long")} branch="Long-window TFT" />
        <TemporalAttentionVisualization explainability={branchExplanation(explainability.data, "short")} branch="Short-window TFT" />
        <TemporalAttentionVisualization explainability={branchExplanation(explainability.data, "long")} branch="Long-window TFT" />
      </div>
      <PredictionFusionExplanation explainability={explainability.data} />
      <RawBackendDetails
        values={[
          { label: "Models", value: models.data },
          { label: "TFT configuration", value: config.data },
          { label: "Training history", value: training.data },
          { label: "Metrics and test predictions", value: metrics.data },
          { label: "Explainability", value: explainability.data },
        ]}
      />
    </div>
  );
}
