import {
  Check,
  CircleAlert,
  Clock3,
  LoaderCircle,
} from "lucide-react";

import type { JobState } from "../types/api";
import { type MessageKey, useI18n } from "../i18n";
import { sentenceCase } from "../lib/format";

interface StateBadgeProps {
  state: JobState | string;
  compact?: boolean;
}

export function StateBadge({ state, compact = false }: StateBadgeProps) {
  const { t } = useI18n();
  const normalized = state.toLowerCase();
  const Icon =
    normalized === "succeeded"
      ? Check
      : normalized === "failed" || normalized === "degraded"
        ? CircleAlert
        : normalized === "running"
          ? LoaderCircle
          : Clock3;
  const stateKey: MessageKey | null =
    normalized === "succeeded"
      ? "Succeeded"
      : normalized === "failed"
        ? "Failed"
        : normalized === "running"
          ? "Generating"
          : normalized === "queued"
            ? "queued"
            : normalized === "degraded"
              ? "Degraded"
              : null;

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
      {stateKey ? t(stateKey) : sentenceCase(state)}
    </span>
  );
}
