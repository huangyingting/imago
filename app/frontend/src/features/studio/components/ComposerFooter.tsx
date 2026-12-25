import { ImagePlus, LoaderCircle, SlidersHorizontal, Sparkles } from "lucide-react";
import type { Dispatch, ReactNode, SetStateAction } from "react";
import type { ImageDescriptionSession } from "../../../components/ImageDescriptionPanel";
import { SegmentedControl } from "../../../components/SegmentedControl";
import { Select, type SelectOption } from "../../../components/Select";
import type { Locale } from "../../../i18n";
import type { GenerationDraft } from "../../../lib/generation";
import type { GenerationDefaults, StudioWorkflowDefinition } from "../../../types/api";
import type { PromptQueuePlan } from "../domain/promptQueue";
import type { ComposerTextParams } from "../text";

interface ComposerFooterProps {
  /** The published workflow the form selects; null until the service lists them. */
  activeWorkflow: StudioWorkflowDefinition | null;
  anyEditUploadBusy: boolean;
  c: (key: string, params?: ComposerTextParams) => string;
  defaults: GenerationDefaults | null;
  descriptionDialog: ImageDescriptionSession & { open: boolean; };
  draft: GenerationDraft | null;
  draftOnly: boolean;
  inspectorOpen: boolean;
  locale: Locale;
  modelOptions?: SelectOption[];
  modelValue?: string;
  onSelectModel?: (model: string) => void;
  onSelectSize?: (sizeKey: string) => void;
  onToggleInspector: () => void;
  promptQueue: PromptQueuePlan;
  promptQueueOverLimit: boolean;
  queueEachLine: boolean;
  repeatCount: 2 | 1 | 4 | 8;
  setDescriptionDialog: Dispatch<SetStateAction<ImageDescriptionSession & { open: boolean; }>>;
  setRepeatCount: Dispatch<SetStateAction<2 | 1 | 4 | 8>>;
  sizeOptions?: Array<{ value: string; label: string; icon?: ReactNode }>;
  sizeValue?: string;
  structureUploadBusy: boolean;
  styleReferenceUploadBusy: boolean;
  submitting: boolean;
}

/** Submit bar: quick model/framing pills, repeat count, Parameters toggle, and Generate. */
export function ComposerFooter({
  activeWorkflow,
  anyEditUploadBusy,
  c,
  defaults,
  descriptionDialog,
  draft,
  draftOnly,
  inspectorOpen,
  locale,
  modelOptions = [],
  modelValue = "",
  onSelectModel,
  onSelectSize,
  onToggleInspector,
  promptQueue,
  promptQueueOverLimit,
  queueEachLine,
  repeatCount,
  setDescriptionDialog,
  setRepeatCount,
  sizeOptions = [],
  sizeValue = "",
  structureUploadBusy,
  styleReferenceUploadBusy,
  submitting,
}: ComposerFooterProps) {
  // A workflow whose prompt is optional runs once on its source image: it
  // offers no prompt description or repeats and is named by its own label.
  const promptOptional = activeWorkflow?.prompt_optional === true;
  return (
    <>
      <footer className="composer__footer">
        <div className="composer__submit">
          <div className="composer__quick-pills">
            {modelOptions.length > 0 && onSelectModel && (
              <div className="composer__quick-select composer__quick-select--model">
                <Select
                  id="dock-model"
                  compact
                  ariaLabel={c("Model")}
                  value={modelValue}
                  onChange={onSelectModel}
                  options={modelOptions}
                  placeholder={c("Model")}
                />
              </div>
            )}
            {sizeOptions.length > 0 && onSelectSize && (
              <div className="composer__quick-select composer__quick-select--size">
                <Select
                  id="dock-size"
                  compact
                  ariaLabel={c("Framing")}
                  value={sizeValue}
                  onChange={onSelectSize}
                  options={sizeOptions}
                  placeholder={c("Framing")}
                />
              </div>
            )}
            {!promptOptional && (
              <button
                type="button"
                className="button button--secondary button--describe"
                aria-expanded={descriptionDialog.open}
                aria-controls="image-description"
                aria-busy={descriptionDialog.loading}
                onClick={() =>
                  setDescriptionDialog((current) => ({
                    ...current,
                    open: true,
                  }))
                }
              >
                {descriptionDialog.loading ? (
                  <LoaderCircle className="spin" size={15} aria-hidden="true" />
                ) : (
                  <ImagePlus size={15} aria-hidden="true" />
                )}
                <span>{c("Describe image")}</span>
              </button>
            )}
            {!queueEachLine && !promptOptional && (
              <SegmentedControl
                id="generation-repeat"
                className="segmented--tight generation-repeat"
                ariaLabel={c("Repeat count")}
                options={([1, 2, 4, 8] as const).map((count) => ({ id: count, label: `×${count}` }))}
                value={repeatCount}
                onChange={setRepeatCount}
                disabled={submitting}
              />
            )}
          </div>

          <div className="composer__primary-actions">
            <button
              type="button"
              id="inspector-toggle"
              className={`button button--secondary button--parameters ${inspectorOpen ? "is-active" : ""}`}
              aria-expanded={inspectorOpen}
              aria-controls="composer-inspector"
              onClick={onToggleInspector}
            >
              <SlidersHorizontal size={15} aria-hidden="true" />
              <span>{c("Parameters")}</span>
            </button>
            <button
              type="submit"
              className="button button--primary button--generate"
              disabled={
                submitting ||
                structureUploadBusy ||
                styleReferenceUploadBusy ||
                anyEditUploadBusy ||
                defaults === null
              }
              aria-busy={
                submitting ||
                structureUploadBusy ||
                styleReferenceUploadBusy
              }
            >
              {submitting ? (
                <LoaderCircle
                  className="spin"
                  size={15}
                  aria-hidden="true"
                />
              ) : (
                <Sparkles size={15} aria-hidden="true" />
              )}
              {promptOptional && activeWorkflow
                ? c(activeWorkflow.label)
                : queueEachLine
                ? promptQueueOverLimit
                  ? c("Review prompt size")
                  : c(
                      promptQueue.prompts.length === 1
                        ? "Queue {count} prompt"
                        : "Queue {count} prompts",
                      {
                        count:
                          promptQueue.prompts.length.toLocaleString(locale),
                      },
                    )
                : repeatCount > 1
                    ? c("Generate ×{count}", { count: repeatCount })
                    : draftOnly
                      ? c("Generate draft")
                      : activeWorkflow?.edit_mode
                        ? c("Apply edit")
                        : activeWorkflow?.canvas === "guidance-references"
                          ? c("Generate guided")
                          : c("Generate")}
            </button>
          </div>
        </div>
      </footer>
    </>
  );
}
