import type { ActionDispatch, Dispatch, FormEvent, RefObject, SetStateAction } from "react";
import type { NotificationInput } from "../../../hooks/useNotifications";
import type { Locale } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import type { GenerationErrors, GenerationFormValues, VisualGuidanceSource } from "../../../lib/generation";
import type { IdentityReference, Job, ModelBackend } from "../../../types/api";
import { planPromptQueue } from "../domain/promptQueue";
import type { StudioSettingsGroup } from "../domain/sections";
import type { StudioFormEvent } from "../state/studioFormReducer";
import type { ComposerTextParams } from "../text";

export interface UseStudioSubmissionInputs {
  activeStructureReference: IdentityReference | null;
  anyEditUploadBusy: boolean;
  c: (key: string, params?: ComposerTextParams) => string;
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  draftOnly: boolean;
  editUploadSeqRef: RefObject<{ source: number; mask: number; }>;
  formRef: RefObject<HTMLFormElement | null>;
  latestValuesRef: RefObject<GenerationFormValues>;
  locale: Locale;
  maxEditRefs: number;
  multiEditRefsEnabled: boolean;
  onAccepted: (job: Job) => void;
  onNotify: (input: NotificationInput) => void;
  queueEachLine: boolean;
  repeatCount: 2 | 1 | 8 | 4;
  revealInvalidSettings: (errors: GenerationErrors) => void;
  selectedBackend: ModelBackend | undefined;
  setAttempted: Dispatch<SetStateAction<boolean>>;
  setEditUploadBusy: Dispatch<SetStateAction<{ source: boolean; mask: boolean; }>>;
  setField: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  setOpenSettings: Dispatch<SetStateAction<Set<StudioSettingsGroup>>>;
  setStructureUploadError: Dispatch<SetStateAction<string | null>>;
  setStyleReferenceUploadError: Dispatch<SetStateAction<string | null>>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
  setSubmitting: Dispatch<SetStateAction<boolean>>;
  structureControlAvailable: boolean;
  structureReference: IdentityReference | null;
  structureUploadBusy: boolean;
  styleReferenceAvailable: boolean;
  styleReferenceCharacterPaths: Set<string>;
  styleReferenceCompatiblePaths: Set<string>;
  styleReferenceEnabled: boolean;
  styleReferenceUploadBusy: boolean;
  styleReferences: IdentityReference[];
  unavailableStyleReferenceIds: ReadonlySet<string>;
  values: GenerationFormValues;
  visualGuidanceSource: VisualGuidanceSource;
}

/** Edit-mode switching, edit-reference upload, and job submission for the Studio form. */
export function useStudioSubmission({
  activeStructureReference,
  anyEditUploadBusy,
  c,
  dispatchForm,
  draftOnly,
  editUploadSeqRef,
  formRef,
  latestValuesRef,
  locale,
  maxEditRefs,
  multiEditRefsEnabled,
  onAccepted,
  onNotify,
  queueEachLine,
  repeatCount,
  revealInvalidSettings,
  selectedBackend,
  setAttempted,
  setEditUploadBusy,
  setField,
  setOpenSettings,
  setStructureUploadError,
  setStyleReferenceUploadError,
  setSubmitError,
  setSubmitting,
  structureControlAvailable,
  structureReference,
  structureUploadBusy,
  styleReferenceAvailable,
  styleReferenceCharacterPaths,
  styleReferenceCompatiblePaths,
  styleReferenceEnabled,
  styleReferenceUploadBusy,
  styleReferences,
  unavailableStyleReferenceIds,
  values,
  visualGuidanceSource,
}: UseStudioSubmissionInputs) {
  const handleEditModeChange = (mode: string) => {
    const nextPatch: Partial<GenerationFormValues> = { editMode: mode };
    if (mode === "remove_background" && selectedBackend?.output_alpha) {
      nextPatch.outputFormat = "png";
    }
    if (mode && (maxEditRefs > 1 || selectedBackend?.output_alpha)) {
      if (values.editUseSourceSize === undefined) {
        nextPatch.editUseSourceSize = true;
      }
      if (!values.editResolution) {
        nextPatch.editResolution = "1024";
      }
    }
    dispatchForm({ type: "patch-fields", values: nextPatch });
    setSubmitError(null);
  };

  const insertEditTag = (tag: string) => {
    const current = latestValuesRef.current.prompt;
    const trimmed = current.trimEnd();
    const next = trimmed ? `${trimmed} ${tag} ` : `${tag} `;
    setField("prompt", next);
  };

  const removeEditRef = (index: number) => {
    if (!multiEditRefsEnabled) {
      // Only the source is shown in single-reference mode; hidden
      // multi-edit references must not slide into its place.
      if (index === 0) setField("editSource", "");
      return;
    }
    const current = [
      ...(latestValuesRef.current.editSource ? [latestValuesRef.current.editSource] : []),
      ...(latestValuesRef.current.editReferences ?? []),
    ];
    current.splice(index, 1);
    dispatchForm({
      type: "patch-fields",
      values: {
        editSource: current[0] ?? "",
        editReferences: current.slice(1),
      },
    });
  };

  const uploadEdit = async (
    files: FileList | File | null | undefined,
    kind: "source" | "mask",
  ) => {
    const list = !files
      ? []
      : files instanceof File
        ? [files]
        : Array.from(files);
    if (list.length === 0) return;
    const seq = editUploadSeqRef.current[kind] + 1;
    editUploadSeqRef.current[kind] = seq;
    setEditUploadBusy((current) => ({ ...current, [kind]: true }));
    try {
      if (kind === "mask" || !multiEditRefsEnabled) {
        const response = await api.uploadEditReference(list[0], kind);
        if (editUploadSeqRef.current[kind] !== seq) return;
        setField(kind === "source" ? "editSource" : "editMask", response.reference.id);
      } else {
        const existing = [
          ...(latestValuesRef.current.editSource ? [latestValuesRef.current.editSource] : []),
          ...(latestValuesRef.current.editReferences ?? []),
        ];
        const remaining = Math.max(0, maxEditRefs - existing.length);
        const batch = list.slice(0, remaining);
        const uploaded: string[] = [];
        for (const file of batch) {
          const response = await api.uploadEditReference(file, "source");
          if (editUploadSeqRef.current[kind] !== seq) return;
          uploaded.push(response.reference.id);
        }
        // Merge with the references present now, not before the uploads:
        // the user may have removed one while the batch was uploading.
        const current = [
          ...(latestValuesRef.current.editSource ? [latestValuesRef.current.editSource] : []),
          ...(latestValuesRef.current.editReferences ?? []),
        ];
        const combined = [...current, ...uploaded].slice(0, maxEditRefs);
        dispatchForm({
          type: "patch-fields",
          values: {
            editSource: combined[0] ?? "",
            editReferences: combined.slice(1),
          },
        });
      }
    } catch (error) {
      if (editUploadSeqRef.current[kind] !== seq) return;
      setSubmitError(errorMessage(error));
    } finally {
      if (editUploadSeqRef.current[kind] === seq) {
        setEditUploadBusy((current) => ({ ...current, [kind]: false }));
      }
    }
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (structureUploadBusy || styleReferenceUploadBusy || anyEditUploadBusy) {
      return;
    }
    if (styleReferenceEnabled && styleReferences.length === 0) {
      setStyleReferenceUploadError(
        c("Add one or two Style Reference images."),
      );
      setOpenSettings((current) => new Set(current).add("style"));
      window.requestAnimationFrame(() => {
        formRef.current
          ?.querySelector<HTMLInputElement>("#style-reference-add")
          ?.focus();
      });
      return;
    }
    if (
      visualGuidanceSource === "reference" &&
      !structureReference
    ) {
      setStructureUploadError(
        c("Upload a reference image before generating."),
      );
      setOpenSettings((current) => new Set(current).add("upscale"));
      window.requestAnimationFrame(() => {
        formRef.current
          ?.querySelector<HTMLInputElement>("#structure-reference")
          ?.focus();
      });
      return;
    }
    setAttempted(true);
    setSubmitError(null);
    // Background removal hides the repeat, draft, and per-line controls, so
    // values left over from another workflow must not apply to it.
    const removingBackground = values.editMode === "remove_background";
    const splitLines = queueEachLine && !removingBackground;
    const asDraft = draftOnly && !removingBackground;
    const nextPlan = planPromptQueue(values, splitLines, locale, {
      backend: selectedBackend,
      identityEnabled: false,
      structureControlAvailable,
      structureControlReference: activeStructureReference,
      styleReferenceAvailable,
      styleReferenceEnabled,
      styleReferences,
      unavailableStyleReferenceIds,
      characterPaths: styleReferenceCharacterPaths,
      styleReferenceCompatiblePaths,
    });
    if (nextPlan.payloads.length === 0) {
      revealInvalidSettings(nextPlan.validation.errors);
      window.requestAnimationFrame(() => {
        const invalid = formRef.current?.querySelector<HTMLElement>(
          '[aria-invalid="true"]',
        );
        invalid?.focus();
      });
      return;
    }
    setSubmitting(true);
    if (!splitLines) {
      let queuedCount = 0;
      try {
        const basePayload = nextPlan.payloads[0];
        const count = removingBackground ? 1 : repeatCount;
        let lastJob: Job | null = null;
        for (let index = 0; index < count; index += 1) {
          const itemPayload = count > 1 && basePayload.params
            ? { ...basePayload, params: { ...basePayload.params, seed: "random" as const } }
            : basePayload;
          const response = await api.submitJob(
            asDraft ? { ...itemPayload, draft: true, enhancement: undefined } : itemPayload,
          );
          queuedCount += 1;
          lastJob = response.job;
          onAccepted(response.job);
        }
        onNotify({
          key: count === 1 && lastJob ? `job:${lastJob.id}` : undefined,
          tone: "success",
          title:
            queuedCount === 1
              ? c("Queued for generation")
              : c("Queued {count} renders", { count: queuedCount.toLocaleString(locale) }),
        });
      } catch (error) {
        const message = errorMessage(error);
        const detail =
          queuedCount > 0
            ? `${c("Queued {count} renders", { count: queuedCount.toLocaleString(locale) })} · ${message}`
            : message;
        setSubmitError(detail);
        onNotify({
          tone: "error",
          title: c("Could not queue that prompt"),
          description: detail,
        });
      } finally {
        setSubmitting(false);
      }
      return;
    }

    const failures: Array<{ line: number; error: unknown }> = [];
    let queued = 0;
    for (const [index, payload] of nextPlan.payloads.entries()) {
      try {
        const response = await api.submitJob(asDraft ? {...payload, draft:true, enhancement:undefined} : payload);
        queued += 1;
        onAccepted(response.job);
      } catch (error) {
        failures.push({
          line: nextPlan.sourceLines[index] ?? index + 1,
          error,
        });
      }
    }
    if (failures.length === 0) {
      onNotify({
        tone: "success",
        title: c(
          queued === 1
            ? "Queued {count} prompt"
            : "Queued {count} prompts",
          { count: queued.toLocaleString(locale) },
        ),
      });
    } else {
      const firstError = errorMessage(failures[0].error);
      const failedLines = failures
        .map(({ line }) => line.toLocaleString(locale))
        .join(", ");
      const lineDetail = c(
        failures.length === 1
          ? "Failed line {lines}: {error}"
          : "Failed lines {lines}: {error}",
        { lines: failedLines, error: firstError },
      );
      const failureDetail = c(
        failures.length === 1
          ? "{count} prompt could not be queued. {error}"
          : "{count} prompts could not be queued. {error}",
        {
          count: failures.length.toLocaleString(locale),
          error: lineDetail,
        },
      );
      const title = queued > 0
        ? c("Queued {queued} of {total} prompts", {
            queued: queued.toLocaleString(locale),
            total: nextPlan.payloads.length.toLocaleString(locale),
          })
        : c("Could not queue these prompts");
      const message = queued > 0 ? `${title}. ${failureDetail}` : lineDetail;
      setSubmitError(message);
      onNotify({
        tone: "error",
        title,
        description: queued > 0 ? failureDetail : lineDetail,
      });
    }
    setSubmitting(false);
  };

  return {
    handleEditModeChange,
    handleSubmit,
    insertEditTag,
    removeEditRef,
    uploadEdit,
  };
}
