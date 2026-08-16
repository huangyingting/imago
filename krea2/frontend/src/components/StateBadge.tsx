import {
  Check,
  CircleAlert,
  Clock3,
  LoaderCircle,
} from "lucide-react";

import type { JobState } from "../types/api";
import { sentenceCase } from "../lib/format";

interface StateBadgeProps {
  state: JobState | string;
  compact?: boolean;
}

export function StateBadge({ state, compact = false }: StateBadgeProps) {
  const normalized = state.toLowerCase();
  const Icon =
    normalized === "succeeded"
      ? Check
      : normalized === "failed" || normalized === "degraded"
        ? CircleAlert
        : normalized === "running"
          ? LoaderCircle
          : Clock3;

  return (
    <span
      className={`state-badge state-badge--${normalized} ${
        compact ? "state-badge--compact" : ""
      }`}
    >
      <Icon
        size={compact ? 12 : 14}
        strokeWidth={2}
        className={normalized === "running" ? "spin" : undefined}
        aria-hidden="true"
      />
      {sentenceCase(state)}
    </span>
  );
}
