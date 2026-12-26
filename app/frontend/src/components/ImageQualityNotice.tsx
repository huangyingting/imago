import { AlertTriangle, Info } from "lucide-react";

import { useI18n, type Translate } from "../i18n";
import type { ImageQualityReport, ImageQualityWarning } from "../types/api";
import { Tooltip } from "./Tooltip";
import { Notice } from "./ui";

function localizedWarning(
  warning: ImageQualityWarning,
  t: Translate,
): { title: string; tip: string } {
  switch (warning.code) {
    case "very_low_resolution":
      return {
        title: t("Very low image resolution"),
        tip: t(
          "Upload a photo at least 768px on its longest side so faces, text, and surface details stay sharp.",
        ),
      };
    case "low_resolution":
      return {
        title: t("Modest image resolution"),
        tip: t(
          "Works for quick drafts, though 1024px or larger produces cleaner identity and fabric texture.",
        ),
      };
    case "downscaled_for_speed":
      return {
        title: t("High-resolution input scaled to working base"),
        tip: t(
          "Editing runs on a fast base canvas (<=2048px); use Finish 4K on your favorite result afterward.",
        ),
      };
    case "extreme_aspect_ratio":
      return {
        title: t("Extreme aspect ratio"),
        tip: t(
          "Very narrow or wide panoramas can stretch composition; cropping closer to 1:1–2:3 gives steadier results.",
        ),
      };
    case "has_transparency":
      return {
        title: t("Transparent background detected"),
        tip: t(
          "Ideal for product cutouts and compositing; standard photo edits will synthesize a full background.",
        ),
      };
    case "flat_image":
      return {
        title: t("Image looks nearly uniform or blank"),
        tip: t(
          "Check that the right photo was uploaded—blank or solid-color inputs cannot guide structure or identity.",
        ),
      };
    case "blurry_image":
      return {
        title: t("Photo appears soft or out of focus"),
        tip: t(
          "A sharper source photo preserves facial likeness, typography, and fine details much more reliably.",
        ),
      };
    case "underexposed":
      return {
        title: t("Photo is very dark"),
        tip: t(
          "Severe underexposure hides shadow detail; a brighter input helps the model read subjects accurately.",
        ),
      };
    case "overexposed":
      return {
        title: t("Photo highlights look blown out"),
        tip: t(
          "Overexposed areas lose texture; a more balanced exposure produces more natural lighting.",
        ),
      };
    case "low_contrast":
      return {
        title: t("Low contrast or hazy photo"),
        tip: t(
          "Consider using Old Photo Restoration first or providing a clearer shot for stronger subject separation.",
        ),
      };
    case "mask_empty":
      return {
        title: t("Mask has no painted region"),
        tip: t(
          "Paint over the target area you want edited before running the workflow.",
        ),
      };
    case "mask_full":
      return {
        title: t("Mask covers the entire image"),
        tip: t(
          "Leave surrounding areas unmasked if you only intend to modify a local region.",
        ),
      };
    default:
      return {
        title: warning.message,
        tip: warning.suggestion ?? "",
      };
  }
}

/** Non-blocking upload image quality check summary with actionable tips. */
export function ImageQualityNotice({
  quality,
  compact = false,
  badge = false,
  iconOnly = false,
  label,
}: {
  quality?: ImageQualityReport | null;
  compact?: boolean;
  badge?: boolean;
  iconOnly?: boolean;
  label?: string;
}) {
  const { t } = useI18n();
  if (!quality || quality.warnings.length === 0) {
    return null;
  }

  const hasWarning = quality.warnings.some((item) => item.severity === "warn");
  const tone =
    quality.grade === "poor"
      ? "poor"
      : hasWarning || quality.grade === "fair"
        ? "caution"
        : "info";

  const summaryTitle =
    tone === "poor"
      ? t("Image quality needs attention")
      : tone === "caution"
        ? t("Image quality tip")
        : t("Input note");

  if (badge) {
    const entries = quality.warnings.map((warning) => localizedWarning(warning, t));
    const tooltipContent = (
      <span className="flex flex-col gap-1">
        {entries.map((entry, idx) => (
          <span key={idx} className="block">
            <strong>{entry.title}</strong>
            {entry.tip ? ` — ${entry.tip}` : ""}
          </span>
        ))}
      </span>
    );
    const accessibleDetail = entries
      .map((entry) => (entry.tip ? `${entry.title} — ${entry.tip}` : entry.title))
      .join(" ");
    const ariaLabel = `${label ? `${label}: ` : ""}${summaryTitle} — ${accessibleDetail}`;
    const chipTone =
      tone === "poor"
        ? "chip--danger"
        : tone === "caution"
          ? "chip--amber"
          : "chip--accent";
    return (
      <Tooltip label={tooltipContent} placement="bottom" openOnClick>
        <button
          type="button"
          className={`chip chip--sm ${chipTone} gap-1 min-h-0 ${iconOnly ? "size-[26px] p-0 flex-none" : ""}`}
          aria-label={ariaLabel}
        >
          {tone === "info" ? (
            <Info size={iconOnly ? 14 : 13} aria-hidden="true" />
          ) : (
            <AlertTriangle size={iconOnly ? 14 : 13} aria-hidden="true" />
          )}
          {!iconOnly && (
            <span>{label ? `${label} · ${summaryTitle}` : summaryTitle}</span>
          )}
        </button>
      </Tooltip>
    );
  }

  const noticeTone = tone === "poor" ? "danger" : tone === "caution" ? "warning" : "info";

  return (
    <Notice
      tone={noticeTone}
      compact={compact}
      role="status"
      ariaLive="polite"
      className="items-stretch [&_.notice__body]:flex [&_.notice__body]:flex-col [&_.notice__body]:gap-[5px]"
    >
      <div className="flex items-center gap-1.5 font-medium">
        {tone === "info" ? (
          <Info size={14} aria-hidden="true" />
        ) : (
          <AlertTriangle size={14} aria-hidden="true" />
        )}
        <span className="quality-notice__summary">
          {label ? `${label} · ` : ""}
          {summaryTitle}
        </span>
        {quality.metrics && (
          <span className="ml-auto font-mono text-2xs text-muted">
            {quality.metrics.width}×{quality.metrics.height}
          </span>
        )}
      </div>

      <ul className="m-0 pl-4 flex flex-col gap-[3px]">
        {quality.warnings.map((warning) => {
          const copy = localizedWarning(warning, t);
          return (
            <li key={warning.code} className="leading-[1.4]">
              <strong>{copy.title}</strong>
              {!compact && copy.tip ? <span> — {copy.tip}</span> : null}
              {compact && copy.tip ? (
                <span className="block text-muted mt-px">{copy.tip}</span>
              ) : null}
            </li>
          );
        })}
      </ul>
    </Notice>
  );
}
