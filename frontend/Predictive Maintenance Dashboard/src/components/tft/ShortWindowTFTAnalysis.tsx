import type { UnknownRecord } from "../../api/types";
import { DynamicFields } from "../ui";
import { windowConfig } from "./data";
import { ChartUnavailable, TFTPanel } from "./TFTPanel";

export function ShortWindowTFTAnalysis({ config }: { config: UnknownRecord | null }) {
  const branch = windowConfig(config, "short");
  return (
    <TFTPanel
      title="Short-window TFT analysis"
      subtitle="Recent-pattern branch · intended research window: 15 operating cycles"
      explanation="This branch focuses on recent sensor behaviour. The intended architecture uses 15 cycles, but the active numerical configuration is shown only when the backend confirms it."
      source="GET /api/v1/tft/config"
    >
      {branch ? (
        <DynamicFields value={branch} />
      ) : (
        <ChartUnavailable message="The TFT configuration response did not include a recognizable short-window branch." />
      )}
    </TFTPanel>
  );
}
