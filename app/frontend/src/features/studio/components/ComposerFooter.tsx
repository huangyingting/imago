import { ImagePlus, LoaderCircle, Sparkles } from "lucide-react";
import type { Dispatch, SetStateAction } from "react";
import type { ImageDescriptionSession } from "../../../components/ImageDescriptionPanel";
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
  locale: Locale;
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

/** Submit bar: repeat count, draft-only, prompt-queue status, and Generate. */
export function ComposerFooter({
  activeWorkflow,
  anyEditUploadBusy,
  c,
  defaults,
  descriptionDialog,
  draft,
  draftOnly,
  locale,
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
      <footer className="composer__footer">
        <div className="composer__submit">
          <div className="composer__primary-actions">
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
              {c("Describe image")}
            </button>
            )}
            {!queueEachLine && !promptOptional && (
              <div
                id="generation-repeat"
                className="segmented segmented--tight generation-repeat"
                role="group"
                aria-label={c("Repeat count")}
              >
                {([1, 2, 4, 8] as const).map((count) => (
                  <button
                    key={count}
                    type="button"
                    className={`segmented__option ${repeatCount === count ? "is-active" : ""}`}
                    aria-pressed={repeatCount === count}
                    disabled={submitting}
                    onClick={() => setRepeatCount(count)}
                  >
                    ×{count}
                  </button>
                ))}
              </div>
            )}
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
