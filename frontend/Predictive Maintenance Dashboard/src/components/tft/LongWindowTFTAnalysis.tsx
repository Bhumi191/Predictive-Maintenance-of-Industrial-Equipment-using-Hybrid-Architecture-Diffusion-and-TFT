import type { UnknownRecord } from "../../api/types";
import { DynamicFields } from "../ui";
import { windowConfig } from "./data";
import { ChartUnavailable, TFTPanel } from "./TFTPanel";

export function LongWindowTFTAnalysis({ config }: { config: UnknownRecord | null }) {
  const branch = windowConfig(config, "long");
  return (
    <TFTPanel
      title="Long-window TFT analysis"
      subtitle="Broader-context branch · intended research window: 30 operating cycles"
      explanation="This branch examines a longer operating history. The intended architecture uses 30 cycles, while the backend response remains the source of truth for the active model."
      source="GET /api/v1/tft/config"
    >
      {branch ? (
        <DynamicFields value={branch} />
      ) : (
        <ChartUnavailable message="The TFT configuration response did not include a recognizable long-window branch." />
      )}
    </TFTPanel>
  );
}
