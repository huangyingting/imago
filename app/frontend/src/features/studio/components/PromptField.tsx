import { Check, Maximize2, Minimize2, Sparkles, X } from "lucide-react";
import {
  useRef,
  type ClipboardEvent,
  type Dispatch,
  type KeyboardEvent,
  type SetStateAction,
} from "react";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
import type { Locale, MessageKey } from "../../../i18n";
import { formatBytes } from "../../../lib/format";
import type {
  GenerationField,
  GenerationFormValues,
} from "../../../lib/generation";
import type { ComposerOptions, LoraSelection, ReferenceMode } from "../../../types/api";
import type { LocalizedLoraItem } from "../conditioning/catalog";
import type { PromptQueuePlan } from "../domain/promptQueue";
import type { ComposerTextParams } from "../text";
import {
  StudioField as Field,
  studioControlDescription as controlDescription,
} from "./StudioField";

const PROMPT_STARTERS: MessageKey[] = [
  "Editorial portrait in soft window light, 85mm film grain",
  "Minimalist concrete pavilion at dusk, warm interior glow",
  "Macro glass perfume bottle on dark volcanic stone, studio rim light",
];

interface PromptFieldProps {
  c: (key: string, params?: ComposerTextParams) => string;
  /** The selected model's declaration of the active edit mode. */
  editReferenceMode?: ReferenceMode;
  draftOnly: boolean;
  expanded?: boolean;
  onToggleExpanded?: () => void;
  onPickStarter?: (prompt: string) => void;
  handlePromptPaste: (event: ClipboardEvent<HTMLTextAreaElement>) => void;
  locale: Locale;
  onQueueEachLineChange: ((enabled: boolean) => void) | undefined;
  onQuickSubmit?: () => void;
  options: ComposerOptions | null;
  promptError: string | undefined;
  promptQueue: PromptQueuePlan;
  promptQueueOverLimit: boolean;
  queueEachLine: boolean;
  setAttempted: Dispatch<SetStateAction<boolean>>;
  setDraftOnly: Dispatch<SetStateAction<boolean>>;
  setField: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  setLocalQueueEachLine: Dispatch<SetStateAction<boolean>>;
  setLoraTriggers: (path: string, triggers: string[], triggerDisabled?: boolean) => void;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  submitting: boolean;
  touch: (field: GenerationField) => void;
  triggerBuckets: { entry: LoraSelection; item: LocalizedLoraItem; }[];
  values: GenerationFormValues;
}

/** Prompt editor with trigger chips, multiline line-number gutter, expand toggle, and batch pills. */
export function PromptField({
  c,
  editReferenceMode,
  draftOnly,
  expanded = false,
  onToggleExpanded,
  onPickStarter,
  handlePromptPaste,
  locale,
  onQueueEachLineChange,
  onQuickSubmit,
  options,
  promptError,
  promptQueue,
  promptQueueOverLimit,
  queueEachLine,
  setAttempted,
  setDraftOnly,
  setField,
  setLocalQueueEachLine,
  setLoraTriggers,
  setSubmitError,
  submitting,
  touch,
  triggerBuckets,
  values,
}: PromptFieldProps) {
  const gutterRef = useRef<HTMLDivElement>(null);
  const maxQueueBytes = options?.limits.max_multiline_prompt_bytes;
  // A mode that supplies its own prompt takes an optional instruction.
  const optionalPrompt = Boolean(editReferenceMode?.default_prompt);
  const rawLines = values.prompt.split("\n");
  const gutterLines = queueEachLine
    ? rawLines.length < 5
      ? [...rawLines, ...Array.from({ length: 5 - rawLines.length }, () => "")]
      : rawLines
    : [];

  return (
    <>
      <Field
        id="prompt"
        label={
          optionalPrompt
            ? c("Optional instruction")
            : c("Prompt")
        }
        error={promptError}
        className={
          optionalPrompt
            ? "field--compact-prompt"
            : "field--grow"
        }
        action={
          triggerBuckets.length > 0 || (!optionalPrompt && onToggleExpanded) ? (
            <>
              {triggerBuckets.length > 0 && (
                <div
                  className="prompt-trigger-buckets flex items-center flex-1 flex-wrap justify-start gap-[5px] min-w-0"
                  aria-label={c("Automatic LoRA triggers")}
                >
                  {triggerBuckets.flatMap(({ entry, item }) => {
                    const available = item.trigger_words ?? [];
                    const active = entry.triggers.filter((trigger) =>
                      available.includes(trigger),
                    );
                    if (item.trigger_policy === "required_one") {
                      if (entry.trigger_disabled) {
                        return [
                          <Tooltip
                            label={item.label}
                            placement="top"
                            key={entry.name}
                          >
                            <button
                              type="button"
                              className="prompt-trigger-restore inline-flex items-center justify-center min-h-[25px] text-muted bg-transparent rounded-full cursor-pointer py-[3px] px-2 font-mono text-2xs hover:text-accent-ink"
                              aria-label={c("Add trigger for {label}", {
                                label: item.label,
                              })}
                              onClick={() =>
                                setLoraTriggers(entry.name, [available[0]])
                              }
                            >
                              {c("Add trigger")}
                            </button>
                          </Tooltip>,
                        ];
                      }
                      return [
                        available.length === 1 ? (
                          <Tooltip
                            label={item.label}
                            placement="top"
                            key={entry.name}
                          >
                            <button
                              type="button"
                              className="prompt-trigger-tag inline-flex items-center gap-1 w-max max-w-full min-h-[25px] py-[3px] px-2 text-muted rounded-full font-mono text-2xs leading-[1.35] wrap-anywhere cursor-pointer active:scale-96 hover:text-accent-ink"
                              aria-label={c("Remove trigger {trigger}", {
                                trigger: available[0],
                              })}
                              onClick={() =>
                                setLoraTriggers(entry.name, [], true)
                              }
                            >
                              {available[0]}
                              <X size={12} aria-hidden="true" />
                            </button>
                          </Tooltip>
                        ) : (
                          <Tooltip
                            label={item.label}
                            placement="top"
                            key={entry.name}
                          >
                            <div className="inline-flex items-center gap-[3px] min-w-0">
                              <div className="prompt-trigger-select flex-initial min-w-0 max-w-full">
                                <Select
                                  id={`prompt-trigger-${item.id}`}
                                  compact
                                  ariaLabel={c("Prompt concept for {label}", {
                                    label: item.label,
                                  })}
                                  value={active[0] ?? ""}
                                  placeholder={c("Required trigger")}
                                  onChange={(trigger) =>
                                    setLoraTriggers(entry.name, [trigger])
                                  }
                                  options={available.map((trigger) => ({
                                    value: trigger,
                                    label: trigger.split(",", 1)[0],
                                    hint: trigger,
                                  }))}
                                />
                              </div>
                              <button
                                type="button"
                                className="prompt-trigger-remove inline-flex items-center justify-center min-h-[25px] text-muted bg-transparent rounded-full cursor-pointer w-[25px] p-0 hover:text-accent-ink"
                                aria-label={c("Remove trigger for {label}", {
                                  label: item.label,
                                })}
                                onClick={() =>
                                  setLoraTriggers(entry.name, [], true)
                                }
                              >
                                <X size={12} aria-hidden="true" />
                              </button>
                            </div>
                          </Tooltip>
                        ),
                      ];
                    }
                    return available.map((trigger) => {
                      const enabled = active.includes(trigger);
                      return (
                        <Tooltip
                          label={item.label}
                          placement="top"
                          key={`${entry.name}:${trigger}`}
                        >
                          <button
                            type="button"
                            className="prompt-trigger-chip inline-flex items-center gap-1 w-max max-w-full min-h-[25px] py-[3px] px-2 text-muted rounded-full font-mono text-2xs leading-[1.35] wrap-anywhere cursor-pointer active:scale-96 aria-pressed:text-accent-ink aria-pressed:bg-accent-soft"
                            aria-pressed={enabled}
                            aria-label={c(
                              enabled
                                ? "Disable {trigger}"
                                : "Enable {trigger}",
                              { trigger },
                            )}
                            onClick={() =>
                              setLoraTriggers(
                                entry.name,
                                enabled
                                  ? entry.triggers.filter(
                                      (candidate) => candidate !== trigger,
                                    )
                                  : [...entry.triggers, trigger],
                              )
                            }
                          >
                            {enabled && <Check size={12} aria-hidden="true" />}
                            {trigger}
                          </button>
                        </Tooltip>
                      );
                    });
                  })}
                </div>
              )}
              {!optionalPrompt && onToggleExpanded && (
                <Tooltip
                  label={c(expanded ? "Restore prompt editor" : "Expand prompt editor")}
                  placement="top"
                >
                  <button
                    type="button"
                    className={`icon-button icon-button--xs icon-button--soft prompt-expand-toggle ml-auto flex-none w-[26px] ${expanded ? "is-active" : ""}`.trim()}
                    aria-pressed={expanded}
                    aria-label={c(
                      expanded ? "Restore prompt editor" : "Expand prompt editor",
                    )}
                    onClick={onToggleExpanded}
                  >
                    {expanded ? (
                      <Minimize2 size={14} aria-hidden="true" />
                    ) : (
                      <Maximize2 size={14} aria-hidden="true" />
                    )}
                  </button>
                </Tooltip>
              )}
            </>
          ) : undefined
        }
      >
        <div
          className={`prompt-input ${queueEachLine && !optionalPrompt ? "prompt-input--multiline" : ""}`.trim()}
        >
          {queueEachLine && !optionalPrompt && (
            <div
              className="prompt-input__gutter absolute z-2 inset-px pt-3 pr-4 pb-7 pl-11 overflow-hidden pointer-events-none text-sm leading-[1.62] whitespace-pre-wrap wrap-break-word"
              ref={gutterRef}
              aria-hidden="true"
            >
              {gutterLines.map((line, index) => {
                const lineNumber = index + 1;
                const isActive = index < rawLines.length && line.trim().length > 0;
                const isInvalid = promptQueue.invalidLine === lineNumber;
                return (
                  <div
                    key={index}
                    className={`prompt-input__line relative ${isActive ? "is-active" : ""} ${isInvalid ? "is-error" : ""}`.trim()}
                  >
                    <span className="prompt-input__line-num -left-11 top-0 absolute w-[34px] pr-1.5 text-right font-mono text-2xs tabular-nums select-none">{lineNumber}</span>
                    <span className="invisible">
                      {line || "\u200b"}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
          <textarea
            id="prompt"
            name="prompt"
            rows={optionalPrompt ? 2 : 5}
            value={values.prompt}
            onChange={(event) => setField("prompt", event.target.value)}
            onPaste={handlePromptPaste}
            onScroll={(event) => {
              if (gutterRef.current) {
                gutterRef.current.scrollTop = event.currentTarget.scrollTop;
              }
            }}
            onKeyDown={(event: KeyboardEvent<HTMLTextAreaElement>) => {
              if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !submitting) {
                event.preventDefault();
                onQuickSubmit?.();
              } else if (event.key === "Escape" && expanded && onToggleExpanded) {
                event.preventDefault();
                onToggleExpanded();
              }
            }}
            onBlur={() => {
              if (values.prompt.trim()) touch("prompt");
            }}
            placeholder={c(
              optionalPrompt
                ? "Leave blank for default background removal, or add a custom instruction..."
                : editReferenceMode
                  ? "Describe how to edit <image1>, <image2>, e.g. keep the subject in <image1> and change the lighting..."
                  : "A cinematic editorial portrait, soft window light, tactile fabrics, quiet confidence...",
            )}
            aria-invalid={Boolean(promptError)}
            aria-describedby={controlDescription("prompt", promptError)}
          />
          <span className="prompt-input__count" aria-hidden="true">
            {values.prompt.length.toLocaleString()}
          </span>
        </div>
        {!optionalPrompt && !editReferenceMode && !values.prompt.trim() && onPickStarter && (
          <div className="surface-row prompt-starters" aria-label={c("Try an idea")}>
            <span className="prompt-starters__label inline-flex items-center gap-1 flex-none text-muted text-2xs font-medium whitespace-nowrap" aria-hidden="true">
              <Sparkles className="text-accent" size={12} />
              <span>{c("Try an idea")}</span>
            </span>
            <div className="prompt-starters__list items-center gap-1.5 min-w-0 pr-4 overflow-x-auto scroll-none">
              {PROMPT_STARTERS.map((starter) => {
                const text = c(starter);
                return (
                  <button
                    key={starter}
                    type="button"
                    className="chip chip--sm chip--surface prompt-starter flex-none block max-w-[280px] py-1 px-2.5 overflow-hidden"
                    onClick={() => onPickStarter(text)}
                  >
                    {text}
                  </button>
                );
              })}
            </div>
          </div>
        )}
        {!optionalPrompt && (
        <div className="prompt-queue-control flex items-center justify-between flex-wrap gap-2.5 min-h-6 text-muted text-xs">
          <div className="inline-flex items-center flex-wrap gap-1.5">
            <label
              htmlFor="prompt-draft-only"
              className={`chip chip--sm chip--surface prompt-toggle-pill ${draftOnly ? "is-checked" : ""}`.trim()}
            >
              <input
                id="prompt-draft-only"
                type="checkbox"
                checked={draftOnly}
                disabled={submitting}
                onChange={(event) => setDraftOnly(event.target.checked)}
              />
              <span>{c("Draft only")}</span>
            </label>
            <label
              htmlFor="prompt-queue-each-line"
              className={`chip chip--sm chip--surface prompt-toggle-pill ${queueEachLine ? "is-checked" : ""}`.trim()}
            >
              <input
                id="prompt-queue-each-line"
                type="checkbox"
                checked={queueEachLine}
                disabled={submitting}
                aria-describedby="prompt-queue-each-line-hint"
                onChange={(event) => {
                  const enabled = event.target.checked;
                  setLocalQueueEachLine(enabled);
                  onQueueEachLineChange?.(enabled);
                  setAttempted(false);
                  setSubmitError(null);
                }}
              />
              <span>{c("Queue each non-empty line separately")}</span>
            </label>
          </div>
          {queueEachLine && (
            <span
              className={`prompt-queue-control__count flex-none font-mono text-2xs ${
                promptQueueOverLimit ? "is-error" : ""
              }`.trim()}
              role="status"
            >
              {promptQueueOverLimit
                ? c("Over the {size} limit", { size: formatBytes(maxQueueBytes ?? 0) })
                : c(
                    promptQueue.prompts.length === 1
                      ? "{count} prompt ready"
                      : "{count} prompts ready",
                    {
                      count:
                        promptQueue.prompts.length.toLocaleString(locale),
                    },
                  )}{" · "}
              {formatBytes(promptQueue.totalBytes)}
              {maxQueueBytes !== undefined && ` / ${formatBytes(maxQueueBytes)}`}
            </span>
          )}
          <span className="sr-only" id="prompt-queue-each-line-hint">
            {options
              ? c(
                "Each line uses the same generation settings. Multiline mode accepts up to {size} total; each non-empty line remains limited to {count} characters.",
                {
                  size: formatBytes(options.limits.max_multiline_prompt_bytes),
                  count: options.limits.max_prompt_length.toLocaleString(locale),
                },
              )
              : c("Each line uses the same generation settings.")}
          </span>
        </div>
        )}
      </Field>
    </>
  );
}
