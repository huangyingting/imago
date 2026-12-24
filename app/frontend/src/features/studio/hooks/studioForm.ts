import type { ActionDispatch, Dispatch, RefObject, SetStateAction } from "react";

import type { GenerationField, GenerationFormValues } from "../../../lib/generation";
import type { ComposerOptions } from "../../../types/api";
import type { StudioFormEvent } from "../state/studioFormReducer";
import type { ComposerTextParams } from "../text";

/** The Studio composer's form as its action hooks share it: the values and
 * how they change, the service's options, and the form's feedback state. */
export interface StudioForm {
  c: (key: string, params?: ComposerTextParams) => string;
  options: ComposerOptions | null;
  values: GenerationFormValues;
  latestValuesRef: RefObject<GenerationFormValues>;
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  setField: <K extends keyof GenerationFormValues>(field: K, value: GenerationFormValues[K]) => void;
  formRef: RefObject<HTMLFormElement | null>;
  setTouched: Dispatch<SetStateAction<Set<GenerationField>>>;
  setSubmitError: Dispatch<SetStateAction<string | null>>;
}
