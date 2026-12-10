import { ArrowRight, GitBranch, Merge } from "lucide-react";
import type { UnknownRecord } from "../../api/types";
import { DynamicFields } from "../ui";
import { firstRecord } from "./data";
import { ChartUnavailable, TFTPanel } from "./TFTPanel";

export function PredictionFusionExplanation({
  explainability,
}: {
  explainability: UnknownRecord | null;
}) {
  const fusion = firstRecord(explainability, [
    "fusion",
    "routing",
    "selection",
    "stacking",
    "prediction_selection",
  ]);
  return (
    <TFTPanel
      title="Prediction selection and fusion"
      subtitle="How branch outputs are routed or combined"
      explanation="The hybrid result may select one temporal branch or combine both with learned weights. The frontend reports only the backend explanation and does not infer a route from sensor readings."
      source="GET /api/v1/tft/explainability"
    >
      <div className="mb-4 grid items-center gap-3 sm:grid-cols-[1fr_auto_1fr_auto_1fr]">
        <div className="rounded-xl bg-teal-50 p-4 text-center">
          <GitBranch className="mx-auto h-5 w-5 text-teal-700" />
          <p className="mt-2 text-xs font-bold">Short-window TFT</p>
        </div>
        <ArrowRight className="mx-auto h-4 w-4 rotate-90 text-slate-300 sm:rotate-0" />
        <div className="rounded-xl bg-blue-50 p-4 text-center">
          <Merge className="mx-auto h-5 w-5 text-blue-700" />
          <p className="mt-2 text-xs font-bold">Learned selection or fusion</p>
        </div>
        <ArrowRight className="mx-auto h-4 w-4 rotate-90 text-slate-300 sm:rotate-0" />
        <div className="rounded-xl bg-slate-100 p-4 text-center">
          <GitBranch className="mx-auto h-5 w-5 text-slate-600" />
          <p className="mt-2 text-xs font-bold">Long-window TFT</p>
        </div>
      </div>
      {fusion ? (
        <DynamicFields value={fusion} />
      ) : (
        <ChartUnavailable message="No recognizable routing, branch-selection or stacking explanation was returned." />
      )}
    </TFTPanel>
  );
}
