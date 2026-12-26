import { ImagePlus, LoaderCircle, SlidersHorizontal, Sparkles } from "lucide-react";
import type { Dispatch, SetStateAction } from "react";
import type { ImageDescriptionSession } from "../../../components/ImageDescriptionPanel";
import { SegmentedControl } from "../../../components/SegmentedControl";
import { Button } from "../../../components/ui";
import type { Locale } from "../../../i18n";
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
  draftOnly: boolean;
  inspectorOpen: boolean;
  locale: Locale;
  onToggleInspector: () => void;
  promptQueue: PromptQueuePlan;
  promptQueueOverLimit: boolean;
  queueEachLine: boolean;
  repeatCount: 2 | 1 | 4 | 8;
  setDescriptionDialog: Dispatch<SetStateAction<ImageDescriptionSession & { open: boolean; }>>;
  setRepeatCount: Dispatch<SetStateAction<2 | 1 | 4 | 8>>;
  structureUploadBusy: boolean;
  styleReferenceUploadBusy: boolean;
  submitting: boolean;
}

/** Submit bar: describe image, repeat count, Parameters toggle, and Generate. */
export function ComposerFooter({
  activeWorkflow,
  anyEditUploadBusy,
  c,
  defaults,
  descriptionDialog,
  draftOnly,
  inspectorOpen,
  locale,
  onToggleInspector,
  promptQueue,
  promptQueueOverLimit,
  queueEachLine,
  repeatCount,
  setDescriptionDialog,
  setRepeatCount,
  structureUploadBusy,
  styleReferenceUploadBusy,
  submitting,
}: ComposerFooterProps) {
  // A workflow whose prompt is optional runs once on its source image: it
  // offers no prompt description or repeats and is named by its own label.
  const promptOptional = activeWorkflow?.prompt_optional === true;
  return (
    <>
      <footer className="composer__footer flex-none">
        <div className="composer__submit flex items-center flex-wrap gap-y-2 gap-x-2.5 justify-between max-tablet:items-stretch max-tablet:flex-wrap">
          <div className="composer__quick-pills flex items-center flex-wrap gap-2">
            {!promptOptional && (
              <Button
                variant="secondary"
                className="button--describe"
                aria-expanded={descriptionDialog.open}
                aria-controls="image-description"
                aria-busy={descriptionDialog.loading}
                icon={
                  descriptionDialog.loading ? (
                    <LoaderCircle className="spin" size={15} aria-hidden="true" />
                  ) : (
                    <ImagePlus size={15} aria-hidden="true" />
                  )
                }
                onClick={() =>
                  setDescriptionDialog((current) => ({
                    ...current,
                    open: true,
                  }))
                }
              >
                <span>{c("Describe image")}</span>
              </Button>
            )}
            {!queueEachLine && !promptOptional && (
              <SegmentedControl
                id="generation-repeat"
                className="segmented--tight generation-repeat inline-flex items-center h-9 p-[3px]"
                ariaLabel={c("Repeat count")}
                options={([1, 2, 4, 8] as const).map((count) => ({ id: count, label: `×${count}` }))}
                value={repeatCount}
                onChange={setRepeatCount}
                disabled={submitting}
              />
            )}
          </div>

          <div className="composer__primary-actions">
            <Button
              id="inspector-toggle"
              variant="secondary"
              active={inspectorOpen}
              className="min-h-8"
              aria-expanded={inspectorOpen}
              aria-controls="composer-inspector"
              icon={
                <SlidersHorizontal
                  size={15}
                  className={`transition-transform duration-(--dur-med) ease-(--ease-spring) ${inspectorOpen ? "rotate-90" : ""}`.trim()}
                  aria-hidden="true"
                />
              }
              onClick={onToggleInspector}
            >
              <span>{c("Parameters")}</span>
            </Button>
            <Button
              type="submit"
              variant="primary"
              className="button--generate"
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
              icon={
                submitting ? (
                  <LoaderCircle
                    className="spin"
                    size={15}
                    aria-hidden="true"
                  />
                ) : (
                  <Sparkles size={15} aria-hidden="true" />
                )
              }
            >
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
            </Button>
          </div>
        </div>
      </footer>
    </>
  );
}
