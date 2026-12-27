import { ChevronsLeftRight } from "lucide-react";
import {
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";

import { Badge } from "./Badge";
import { RangeField } from "./RangeField";

export interface BeforeAfterStageProps {
  /** Interaction mode: interactive pointer drag ("drag") or hover-to-reveal wipe ("hover"). */
  interaction?: "drag" | "hover";
  /** Clipped left-side image (revealed from 0% to `split`%). */
  leftSrc?: string;
  leftAlt: string;
  leftLabel?: ReactNode;
  /** Base right-side image (always visible underneath). */
  rightSrc: string;
  rightAlt: string;
  rightLabel?: ReactNode;
  /** Controlled split percentage (0–100). */
  split?: number;
  defaultSplit?: number;
  minSplit?: number;
  maxSplit?: number;
  onSplitChange?: (pct: number) => void;
  /** Whether this component handles pointer drag directly (set false when an outer pan/zoom stage coordinates dragging). */
  handlePointerDrag?: boolean;
  /** Optional transform style applied to both image layers (e.g. zoom & pan). */
  transformStyle?: CSSProperties;
  animatedTransform?: boolean;
  isZoomed?: boolean;
  /** Accessible label for the optional range slider or stage group. */
  rangeLabel?: string;
  rangePlacement?: "overlay" | "below" | "none";
  /** Hover-mode idle pill shown before hovering/focusing. */
  idleBadge?: ReactNode;
  transparent?: boolean;
  ariaLabel?: string;
  className?: string;
  frameClassName?: string;
  imgClassName?: string;
  dividerClassName?: string;
  /** Optional data-* attribute placed on the clipped left image (e.g. preview tests). */
  leftImageDataPreview?: boolean;
}

/** Unified before/after split curtain shared by Edit, Redraw, and Workflow previews. */
export function BeforeAfterStage({
  interaction = "drag",
  leftSrc,
  leftAlt,
  leftLabel,
  rightSrc,
  rightAlt,
  rightLabel,
  split: controlledSplit,
  defaultSplit = 50,
  minSplit = 0,
  maxSplit = 100,
  onSplitChange,
  handlePointerDrag = true,
  transformStyle,
  animatedTransform = false,
  isZoomed = false,
  rangeLabel,
  rangePlacement = "none",
  idleBadge,
  transparent = false,
  ariaLabel,
  className = "",
  frameClassName = "",
  imgClassName = "",
  dividerClassName = "",
  leftImageDataPreview = false,
}: BeforeAfterStageProps) {
  const [uncontrolledSplit, setUncontrolledSplit] = useState(defaultSplit);
  const [engaged, setEngaged] = useState(interaction === "drag");
  const [hovering, setHovering] = useState(false);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const split = controlledSplit ?? uncontrolledSplit;
  const setSplit = (next: number) => {
    const clamped = Math.max(minSplit, Math.min(maxSplit, Math.round(next)));
    if (controlledSplit === undefined) {
      setUncontrolledSplit(clamped);
    }
    onSplitChange?.(clamped);
  };

  const updateFromClientX = (clientX: number) => {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    setSplit(((clientX - rect.left) / rect.width) * 100);
  };

  if (interaction === "hover") {
    return (
      <div
        ref={stageRef}
        className={`before-after before-after--hover ${transparent ? "media-checkerboard" : "bg-media"} ${hovering ? "is-hovering" : ""} ${className}`.trim()}
        role="group"
        aria-label={ariaLabel}
        tabIndex={0}
        onPointerEnter={(event) => {
          setEngaged(true);
          setHovering(true);
          if (event.pointerType === "mouse") {
            updateFromClientX(event.clientX);
          }
        }}
        onPointerMove={(event) => {
          if (event.pointerType === "mouse" && hovering) {
            updateFromClientX(event.clientX);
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
          setSplit(50);
        }}
      >
        <img
          className={`media-cover absolute inset-0 z-1 ${transparent ? "object-contain" : ""} ${imgClassName}`.trim()}
          src={rightSrc}
          alt={rightAlt}
          loading="lazy"
          decoding="async"
        />

        {engaged && leftSrc && (
          <div
            className="absolute inset-0 overflow-hidden z-2 transition-[clip-path] duration-75 ease-linear"
            style={{
              clipPath: hovering
                ? `inset(0 ${100 - split}% 0 0)`
                : "inset(0 100% 0 0)",
            }}
          >
            <img
              className={`media-cover absolute inset-0 z-2 ${transparent ? "object-contain" : ""} ${imgClassName}`.trim()}
              data-preview-before={leftImageDataPreview ? "true" : undefined}
              src={leftSrc}
              alt={leftAlt}
              decoding="async"
            />
          </div>
        )}

        {hovering && leftSrc && (
          <div
            className={`before-after__divider pointer-events-none ${dividerClassName}`.trim()}
            style={{ left: `${split}%` }}
            aria-hidden="true"
          />
        )}

        {leftSrc && (
          <div className="top-2 left-2 right-2 absolute flex items-center justify-between gap-1.5 pointer-events-none z-4">
            {hovering ? (
              <>
                {leftLabel && <Badge tone="overlay">{leftLabel}</Badge>}
                {rightLabel && (
                  <Badge tone="overlay" className="ml-auto">
                    {rightLabel}
                  </Badge>
                )}
              </>
            ) : (
              idleBadge
            )}
          </div>
        )}
      </div>
    );
  }

  const pointerProps = handlePointerDrag
    ? {
        onPointerDown: (event: ReactPointerEvent<HTMLDivElement>) => {
          if (event.pointerType === "mouse" && event.button !== 0) return;
          draggingRef.current = true;
          try {
            event.currentTarget.setPointerCapture(event.pointerId);
          } catch {
            // Synthetic test events may not support pointer capture.
          }
          updateFromClientX(event.clientX);
        },
        onPointerMove: (event: ReactPointerEvent<HTMLDivElement>) => {
          if (!draggingRef.current) return;
          updateFromClientX(event.clientX);
        },
        onPointerUp: (event: ReactPointerEvent<HTMLDivElement>) => {
          draggingRef.current = false;
          try {
            if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
              event.currentTarget.releasePointerCapture(event.pointerId);
            }
          } catch {
            // Ignore capture release errors on detached pointers.
          }
        },
        onPointerCancel: () => {
          draggingRef.current = false;
        },
      }
    : {};

  const transformClass = transformStyle
    ? `origin-center will-change-transform size-full flex items-center justify-center ${animatedTransform ? "transition-transform duration-med ease-out-expo" : ""}`.trim()
    : "";

  const frame = (
    <div
      ref={stageRef}
      className={`before-after before-after--drag ${frameClassName}`.trim()}
      data-zoomed={isZoomed ? "true" : "false"}
      {...pointerProps}
    >
      {transformStyle ? (
        <>
          <div className={`[grid-area:1/1] ${transformClass}`} style={transformStyle}>
            <img
              className={`[grid-area:1/1] block max-w-full max-h-full object-contain pointer-events-none ${imgClassName}`.trim()}
              src={rightSrc}
              alt={rightAlt}
              draggable={false}
            />
          </div>
          {leftSrc && (
            <div
              className="[grid-area:1/1] size-full flex items-center justify-center pointer-events-none"
              style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
            >
              <div className={transformClass} style={transformStyle}>
                <img
                  className={`[grid-area:1/1] block max-w-full max-h-full object-contain pointer-events-none ${imgClassName}`.trim()}
                  src={leftSrc}
                  alt={leftAlt}
                  draggable={false}
                />
              </div>
            </div>
          )}
        </>
      ) : (
        <>
          <img
            className={`block w-auto h-auto max-w-full ${imgClassName}`.trim()}
            src={rightSrc}
            alt={rightAlt}
            draggable={false}
          />
          {leftSrc && (
            <div
              className="absolute inset-0 pointer-events-none"
              style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
            >
              <img
                className={`block size-full max-w-full object-contain ${imgClassName}`.trim()}
                src={leftSrc}
                alt={leftAlt}
                draggable={false}
              />
            </div>
          )}
        </>
      )}

      <div
        className={`before-after__divider ${dividerClassName}`.trim()}
        data-compare-handle="true"
        style={{ left: `${split}%` }}
      >
        <span className="before-after__handle" data-compare-handle="true" aria-hidden="true">
          <ChevronsLeftRight size={13} />
        </span>
      </div>

      {leftLabel && (
        <Badge tone="overlay" className="top-2.5 left-2.5 absolute pointer-events-none z-4">
          {leftLabel}
        </Badge>
      )}
      {rightLabel && (
        <Badge tone="overlay" className="top-2.5 right-2.5 absolute pointer-events-none z-4">
          {rightLabel}
        </Badge>
      )}

      {rangePlacement === "overlay" && rangeLabel && (
        <RangeField
          bare
          min={minSplit}
          max={maxSplit}
          value={split}
          ariaLabel={rangeLabel}
          className="absolute inset-x-3 bottom-2.5 top-auto w-[calc(100%_-_24px)] z-4"
          sliderClassName="w-full cursor-ew-resize"
          onChange={setSplit}
        />
      )}
    </div>
  );

  if (rangePlacement === "below" && rangeLabel) {
    return (
      <div className={`flex flex-col items-center gap-3 max-w-full max-h-full ${className}`.trim()}>
        {frame}
        <RangeField
          inline
          className="gap-2.5 py-[5px] px-3.5 rounded-full bg-panel border border-line-strong shadow-media"
          sliderClassName="w-[min(260px,52vw)] h-[22px]"
          label={rangeLabel}
          min={minSplit}
          max={maxSplit}
          value={split}
          displayValue={`${split}%`}
          onChange={setSplit}
        />
      </div>
    );
  }

  return className ? <div className={className}>{frame}</div> : frame;
}
