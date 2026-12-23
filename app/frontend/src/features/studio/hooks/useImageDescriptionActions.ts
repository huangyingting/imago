import type { ClipboardEvent, Dispatch, RefObject, SetStateAction } from "react";
import type { ImageDescriptionSession } from "../../../components/ImageDescriptionPanel";
import type { Translate } from "../../../i18n";
import { api, errorMessage } from "../../../lib/api";
import type { GenerationFormValues } from "../../../lib/generation";
import { clipboardImage, imageUploadError } from "../../../lib/imageDescription";
import type { ComposerLimits } from "../../../types/api";

export interface UseImageDescriptionActionsInputs {
  descriptionAbortRef: RefObject<AbortController | null>;
  descriptionDialog: ImageDescriptionSession & { open: boolean; };
  descriptionRequestRef: RefObject<number>;
  formRef: RefObject<HTMLFormElement | null>;
  /** The service's upload rules; absent until the composer options load. */
  limits: ComposerLimits | undefined;
  setDescriptionDialog: Dispatch<SetStateAction<ImageDescriptionSession & { open: boolean; }>>;
  setField: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  t: Translate;
}

/** Image description from uploads and pasted images into the prompt or negative prompt. */
export function useImageDescriptionActions({
  descriptionAbortRef,
  descriptionDialog,
  descriptionRequestRef,
  formRef,
  limits,
  setDescriptionDialog,
  setField,
  t,
}: UseImageDescriptionActionsInputs) {
  const describeFile = async (file: File) => {
    const validationError = limits ? imageUploadError(file, limits, t) : null;
    if (validationError) {
      descriptionRequestRef.current += 1;
      descriptionAbortRef.current?.abort();
      setDescriptionDialog({
        open: true,
        file: null,
        description: "",
        loading: false,
        error: validationError,
      });
      return;
    }

    const request = descriptionRequestRef.current + 1;
    descriptionRequestRef.current = request;
    descriptionAbortRef.current?.abort();
    const controller = new AbortController();
    descriptionAbortRef.current = controller;
    setDescriptionDialog({
      open: true,
      file,
      description: "",
      loading: true,
      error: null,
    });
    try {
      const response = await api.describeImage(file, controller.signal);
      if (descriptionRequestRef.current !== request || controller.signal.aborted) {
        return;
      }
      setDescriptionDialog((current) => ({
        ...current,
        description: response.description,
        loading: false,
      }));
    } catch (error) {
      if (descriptionRequestRef.current !== request || controller.signal.aborted) {
        return;
      }
      setDescriptionDialog((current) => ({
        ...current,
        loading: false,
        error: errorMessage(error),
      }));
    }
  };

  const handlePromptPaste = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    const file = clipboardImage(event.clipboardData);
    if (!file) {
      return;
    }
    event.preventDefault();
    if (descriptionDialog.loading) {
      setDescriptionDialog((current) => ({ ...current, open: true }));
      return;
    }
    void describeFile(file);
  };

  const handleNegativePromptPaste = (
    event: ClipboardEvent<HTMLInputElement>,
  ) => {
    const text = event.clipboardData.getData("text/plain");
    if (!/[\r\n]/.test(text)) return;
    event.preventDefault();
    const input = event.currentTarget;
    input.setRangeText(
      text.replace(/[\r\n]+/g, ", "),
      input.selectionStart ?? input.value.length,
      input.selectionEnd ?? input.value.length,
      "end",
    );
    setField("negativePrompt", input.value);
  };

  const useImageDescription = () => {
    const description = descriptionDialog.description.trim();
    if (!description) {
      return;
    }
    setField("prompt", description);
    descriptionRequestRef.current += 1;
    descriptionAbortRef.current?.abort();
    setDescriptionDialog({
      open: false,
      file: null,
      description: "",
      loading: false,
      error: null,
    });
    window.requestAnimationFrame(() => {
      formRef.current?.querySelector<HTMLTextAreaElement>("#prompt")?.focus();
    });
  };

  return {
    describeFile,
    handleNegativePromptPaste,
    handlePromptPaste,
    useImageDescription,
  };
}
