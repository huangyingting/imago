import { useRef, useState } from "react";
import { Columns2, Layers } from "lucide-react";

import { Tooltip } from "../../../components/Tooltip";
import { Badge } from "../../../components/ui";
import { useI18n } from "../../../i18n";
import type { TemplatePreview, TemplatePreviewFrame } from "../../../types/api";

function frameLabel(
  frame: TemplatePreviewFrame | undefined,
  locale: string,
): string {
  if (!frame) return "";
  const translated = frame.i18n?.[locale]?.label;
  if (translated) return translated;
  return frame.label ?? "";
}

/** Interactive WebP showcase preview for workflow template cards.
 *
 * Bandwidth discipline:
 * - Only the hero frame (After for before/after, Shot 1 for multi-shot) plus
 *   the tiny optional input PiP thumbnail load initially (`loading="lazy"`).
 * - Secondary frames (`before` wipe image, or `frames[1..N]` scrub targets)
 *   are not requested until the user hovers, focuses, or taps the card.
 */
export function TemplatePreviewMedia({
  preview,
  title,
}: {
  preview?: TemplatePreview;
  title: string;
}) {
  const { locale, t } = useI18n();
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [engaged, setEngaged] = useState(false);
  const [hovering, setHovering] = useState(false);
  const [splitPct, setSplitPct] = useState(46);
  const [activeIndex, setActiveIndex] = useState(0);

  if (!preview) return null;

  if (preview.kind === "before_after" || preview.kind === "single") {
    const afterUrl = preview.after?.url;
    const beforeUrl = preview.kind === "before_after" ? preview.before?.url : undefined;
    if (!afterUrl) return null;

    const beforeText = frameLabel(preview.before, locale) || t("Before");
    const afterText = frameLabel(preview.after, locale) || t("After");

    const updateSplit = (clientX: number) => {
      const rect = stageRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setSplitPct(Math.max(8, Math.min(92, pct)));
    };

    return (
      <div
        ref={stageRef}
        className={`workflow-preview focus-visible:outline-2 focus-visible:outline-accent-fill focus-visible:outline-offset-2 relative w-full aspect-video overflow-hidden rounded-sm border border-line select-none isolate cursor-ew-resize ${preview.transparent ? "media-checkerboard" : "bg-mat"} ${hovering ? "is-hovering" : ""}`}
        role="group"
        aria-label={t("{title} before and after preview", { title })}
        tabIndex={0}
        onPointerEnter={(event) => {
          setEngaged(true);
          setHovering(true);
          if (event.pointerType === "mouse") {
            updateSplit(event.clientX);
          }
        }}
        onPointerMove={(event) => {
          if (event.pointerType === "mouse" && hovering) {
            updateSplit(event.clientX);
          }
        }}
        onPointerLeave={() => {
          setHovering(false);
        }}
        onFocus={() => {
          setEngaged(true);
          setHovering(true);
        }}
        onBlur={() => {
          setHovering(false);
        }}
        onClick={(event) => {
          event.stopPropagation();
          setEngaged(true);
          setHovering((prev) => !prev);
          setSplitPct(50);
        }}
      >
        <img
          className={`media-cover absolute inset-0 z-1 ${preview.transparent ? "object-contain" : ""}`}
          src={afterUrl}
          alt={`${title} — ${afterText}`}
          loading="lazy"
          decoding="async"
        />

        {engaged && beforeUrl && (
          <div
            className="absolute inset-0 overflow-hidden z-2 transition-[clip-path] duration-75 ease-linear"
            style={{
              clipPath: hovering
                ? `inset(0 ${100 - splitPct}% 0 0)`
                : "inset(0 100% 0 0)",
            }}
          >
            <img
              className={`media-cover absolute inset-0 z-2 ${preview.transparent ? "object-contain" : ""}`}
              data-preview-before="true"
              src={beforeUrl}
              alt={`${title} — ${beforeText}`}
              decoding="async"
            />
          </div>
        )}

        {hovering && beforeUrl && (
          <div
            className="workflow-preview__divider top-0 bottom-0 absolute w-0.5 bg-media-ink shadow-media pointer-events-none z-3"
            style={{ left: `${splitPct}%` }}
            aria-hidden="true"
          />
        )}

        {beforeUrl && (
          <div className="top-2 left-2 right-2 absolute flex items-center justify-between gap-1.5 pointer-events-none z-4">
            {hovering ? (
              <>
                <Badge tone="overlay">{beforeText}</Badge>
                <Badge tone="overlay" className="ml-auto">
                  {afterText}
                </Badge>
              </>
            ) : (
              <Badge tone="overlay">
                <Columns2 size={11} aria-hidden="true" />
                <span>{t("Hover to compare")}</span>
              </Badge>
            )}
          </div>
        )}
      </div>
    );
  }

  // multi_shot mode: lazy hover-scrub across generated frames + optional source PiP
  const frames = (preview.frames ?? []).filter((f) => Boolean(f.url));
  if (frames.length === 0) return null;

  const clampedIndex = Math.min(activeIndex, frames.length - 1);
  const currentFrame = frames[clampedIndex];
  const currentLabel = frameLabel(currentFrame, locale);
  const inputUrl = preview.input?.url;

  const scrubToClientX = (clientX: number) => {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(0.9999, (clientX - rect.left) / rect.width));
    setActiveIndex(Math.floor(ratio * frames.length));
  };

  return (
    <div
      ref={stageRef}
      className={`workflow-preview bg-mat focus-visible:outline-2 focus-visible:outline-accent-fill focus-visible:outline-offset-2 relative w-full aspect-video overflow-hidden rounded-sm border border-line select-none isolate cursor-pointer ${hovering ? "is-hovering" : ""}`}
      role="group"
      aria-label={t("{title} multi-shot preview", { title })}
      tabIndex={0}
      onPointerEnter={(event) => {
        setEngaged(true);
        setHovering(true);
        if (event.pointerType === "mouse" && frames.length > 1) {
          scrubToClientX(event.clientX);
        }
      }}
      onPointerMove={(event) => {
        if (event.pointerType === "mouse" && hovering && frames.length > 1) {
          scrubToClientX(event.clientX);
        }
      }}
      onPointerLeave={() => {
        setHovering(false);
        setActiveIndex(0);
      }}
      onFocus={() => {
        setEngaged(true);
        setHovering(true);
      }}
      onBlur={() => {
        setHovering(false);
        setActiveIndex(0);
      }}
      onKeyDown={(event) => {
        if (frames.length <= 1) return;
        if (event.key === "ArrowRight") {
          event.preventDefault();
          setEngaged(true);
          setActiveIndex((idx) => (idx + 1) % frames.length);
        } else if (event.key === "ArrowLeft") {
          event.preventDefault();
          setEngaged(true);
          setActiveIndex((idx) => (idx - 1 + frames.length) % frames.length);
        }
      }}
    >
      {frames.map((frame, index) => {
        const shouldMount = index === 0 || engaged;
        if (!shouldMount || !frame.url) return null;
        const label = frameLabel(frame, locale);
        return (
          <img
            key={frame.file}
            className={`media-cover workflow-preview__frame absolute inset-0 transition-opacity duration-150 ${index === clampedIndex ? "is-active opacity-100" : "opacity-0"}`}
            src={frame.url}
            alt={label ? `${title} — ${label}` : title}
            loading={index === 0 ? "lazy" : "eager"}
            decoding="async"
          />
        );
      })}

      <div className="top-2 left-2 right-2 absolute flex items-center justify-between gap-1.5 pointer-events-none z-4">
        <Badge tone="overlay">
          <Layers size={11} aria-hidden="true" />
          <span>
            {hovering && currentLabel
              ? currentLabel
              : t("{count} preview shots", { count: frames.length })}
          </span>
        </Badge>
      </div>

      {inputUrl && (
        <Tooltip
          label={frameLabel(preview.input, locale) || t("Input reference")}
          placement="top"
        >
          <div className="workflow-preview__input-pip left-2 bottom-3.5 size-12 absolute rounded-xs overflow-hidden shadow-media bg-media border-2 border-media-ink z-4">
            <img
              className="media-cover"
              src={inputUrl}
              alt={frameLabel(preview.input, locale) || t("Input reference")}
              loading="lazy"
              decoding="async"
            />
            <span className="absolute left-0 right-0 bottom-0 py-px px-[3px] bg-media-overlay text-media-ink text-2xs text-center leading-[1.25]">{t("Input")}</span>
          </div>
        </Tooltip>
      )}

      {frames.length > 1 && (
        <div className="left-2 right-2 bottom-1.5 absolute flex gap-1 z-4" aria-hidden="true">
          {frames.map((frame, index) => (
            <button
              key={frame.file}
              type="button"
              tabIndex={-1}
              className={`flex-1 h-[3px] p-0 border-0 rounded-full cursor-pointer transition-[background-color,transform] duration-150 ${index === clampedIndex ? "bg-media-ink" : "bg-media-line"}`}
              onClick={(event) => {
                event.stopPropagation();
                setEngaged(true);
                setActiveIndex(index);
              }}
            />
          ))}
        </div>
      )}
    </div>
  );
}
