import { Search, X } from "lucide-react";
import type { Ref } from "react";

import { Tooltip } from "../Tooltip";

export interface SearchInputProps {
  value: string;
  onChange: (value: string) => void;
  onClear?: () => void;
  placeholder?: string;
  ariaLabel: string;
  clearLabel?: string;
  /** Wrap the clear button in a Tooltip when shown. */
  clearTooltip?: boolean;
  compact?: boolean;
  showIcon?: boolean;
  iconSize?: number;
  maxLength?: number;
  role?: string;
  inputRef?: Ref<HTMLInputElement>;
  className?: string;
}

export function SearchInput({
  value,
  onChange,
  onClear,
  placeholder,
  ariaLabel,
  clearLabel,
  clearTooltip = false,
  compact = false,
  showIcon = true,
  iconSize,
  maxLength,
  role,
  inputRef,
  className = "",
}: SearchInputProps) {
  const resolvedIconSize = iconSize ?? (compact ? 14 : 16);
  const handleClear = onClear ?? (() => onChange(""));

  const clearButton =
    value && clearLabel ? (
      <button
        type="button"
        className="search-input__clear"
        onClick={handleClear}
        aria-label={clearLabel}
      >
        <X size={compact ? 13 : 14} aria-hidden="true" />
      </button>
    ) : null;

  return (
    <div
      className={`search-input ${compact ? "search-input--compact" : ""} ${className}`.trim()}
      role={role}
    >
      {showIcon && <Search size={resolvedIconSize} aria-hidden="true" />}
      <input
        ref={inputRef}
        type="search"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        aria-label={ariaLabel}
        maxLength={maxLength}
      />
      {clearButton &&
        (clearTooltip ? (
          <Tooltip label={clearLabel!} placement="left">
            {clearButton}
          </Tooltip>
        ) : (
          clearButton
        ))}
    </div>
  );
}
