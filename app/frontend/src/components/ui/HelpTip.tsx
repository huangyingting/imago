import { Info } from "lucide-react";

import { Tooltip } from "../Tooltip";
import type { TooltipPlacement } from "./IconButton";

export interface HelpTipProps {
  /** Tooltip guidance text. */
  label: string;
  /** Optional accessible label when different from the tooltip text. */
  ariaLabel?: string;
  placement?: TooltipPlacement;
  iconSize?: number;
  className?: string;
}

export function HelpTip({
  label,
  ariaLabel,
  placement = "top",
  iconSize = 13,
  className = "",
}: HelpTipProps) {
  return (
    <Tooltip label={label} placement={placement}>
      <button
        type="button"
        className={`field__info ${className}`.trim()}
        aria-label={ariaLabel ?? label}
      >
        <Info size={iconSize} aria-hidden="true" />
      </button>
    </Tooltip>
  );
}
