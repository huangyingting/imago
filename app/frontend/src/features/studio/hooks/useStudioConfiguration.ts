import {
  type ActionDispatch,
  type Dispatch,
  type RefObject,
  type SetStateAction,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import type { NotificationInput } from "../../../hooks/useNotifications";
import { api, errorMessage } from "../../../lib/api";
import {
  INITIAL_GENERATION_FORM,
  type GenerationFormValues,
} from "../../../lib/generation";
import type {
  ComposerOptions,
  GenerationDefaults,
  LoraCollection,
  Recipe,
  RecipesResponse,
} from "../../../types/api";
import { formFromDefaults } from "../domain/hydration";
import type { StudioFormEvent } from "../state/studioFormReducer";
import type { ComposerTextParams } from "../text";

export interface StandardSamplingSnapshot {
  steps: string;
  cfg: string;
  sampler: GenerationFormValues["sampler"];
  scheduler: GenerationFormValues["scheduler"];
  promptAdherenceStrength: string;
}

export interface UseStudioConfigurationOptions {
  c: (key: string, params?: ComposerTextParams) => string;
  latestOverridesRef: RefObject<Partial<GenerationFormValues>>;
  standardSamplingRef: RefObject<StandardSamplingSnapshot>;
  recipeSelectionEstablishedRef: RefObject<boolean>;
  setSelectedRecipeId: Dispatch<SetStateAction<string>>;
  dispatchForm: ActionDispatch<[event: StudioFormEvent]>;
  onNotify: (input: NotificationInput) => void;
}

export interface StudioConfigurationState {
  defaults: GenerationDefaults | null;
  setDefaults: Dispatch<SetStateAction<GenerationDefaults | null>>;
  setBaseOptions: Dispatch<SetStateAction<ComposerOptions | null>>;
  options: ComposerOptions | null;
  recipes: Recipe[];
  setRecipes: Dispatch<SetStateAction<Recipe[]>>;
  recipesLoaded: boolean;
  defaultRecipeId: string;
  setDefaultRecipeId: Dispatch<SetStateAction<string>>;
  originalRecipeId: string;
  setOriginalRecipeId: Dispatch<SetStateAction<string>>;
  configurationError: string | null;
}

/**
 * Loads and hydrates Studio defaults, LoRA catalogs, and recipes from the
 * TanStack Query cache on layout paint, then revalidates against the service.
 */
export function useStudioConfiguration({
  c,
  latestOverridesRef,
  standardSamplingRef,
  recipeSelectionEstablishedRef,
  setSelectedRecipeId,
  dispatchForm,
  onNotify,
}: UseStudioConfigurationOptions): StudioConfigurationState {
  const [defaults, setDefaults] = useState<GenerationDefaults | null>(null);
  const [baseOptions, setBaseOptions] = useState<ComposerOptions | null>(null);
  const [loraCollections, setLoraCollections] = useState<LoraCollection[] | null>(
    () => api.cachedLoras()?.lora_collections ?? null,
  );
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [recipesLoaded, setRecipesLoaded] = useState(false);
  const [defaultRecipeId, setDefaultRecipeId] = useState("");
  const [originalRecipeId, setOriginalRecipeId] = useState("");
  const [configurationError, setConfigurationError] = useState<string | null>(
    null,
  );

  const options = useMemo<ComposerOptions | null>(
    () =>
      baseOptions
        ? {
            ...baseOptions,
            lora_collections: loraCollections ?? baseOptions.lora_collections,
          }
        : null,
    [baseOptions, loraCollections],
  );

  const reportConfigurationLoadError = useEffectEvent((error: unknown) => {
    setConfigurationError(
      c("Could not load {surface} configuration: {error}", {
        surface: c("Studio"),
        error: errorMessage(error),
      }),
    );
  });

  const reportRecipeLoadError = useEffectEvent((error: unknown) => {
    onNotify({
      key: "studio:recipes",
      tone: "error",
      title: c("Could not load recipes"),
      description: errorMessage(error),
    });
  });

  const appliedDefaultsRef = useRef<GenerationDefaults | null>(null);
  const applyDefaults = useEffectEvent((response: GenerationDefaults) => {
    if (appliedDefaultsRef.current === response) {
      return;
    }
    appliedDefaultsRef.current = response;
    const hydratedDefaults = formFromDefaults(
      INITIAL_GENERATION_FORM,
      response,
    );
    const hydratedValues = {
      ...hydratedDefaults,
      ...latestOverridesRef.current,
    };
    standardSamplingRef.current = {
      steps: hydratedValues.steps,
      cfg: hydratedValues.cfg,
      sampler: hydratedValues.sampler,
      scheduler: hydratedValues.scheduler,
      promptAdherenceStrength: hydratedValues.promptAdherenceStrength,
    };
    setConfigurationError(null);
    setDefaults(response);
    setBaseOptions(response.options);
    setDefaultRecipeId(response.default_recipe_id);
    setOriginalRecipeId(response.original_recipe_id);
    if (!recipeSelectionEstablishedRef.current) {
      recipeSelectionEstablishedRef.current = true;
      setSelectedRecipeId(response.default_recipe_id);
    }
    dispatchForm({
      type: "hydrate-defaults",
      values: hydratedDefaults,
      visualRelayPresets: response.options.visual_relay_presets,
      modelBackends: response.options.model_backends,
    });
  });

  const appliedRecipesRef = useRef<RecipesResponse | null>(null);
  const applyRecipes = useEffectEvent((response: RecipesResponse) => {
    if (appliedRecipesRef.current === response) {
      return;
    }
    appliedRecipesRef.current = response;
    setRecipes(response.recipes);
    setRecipesLoaded(true);
    setDefaultRecipeId(response.default_recipe_id);
    setOriginalRecipeId(response.original_recipe_id);
  });

  // Returning to the Studio paints the last configuration before the
  // revalidating fetches below settle.
  useLayoutEffect(() => {
    const cachedDefaults = api.cachedDefaults();
    if (cachedDefaults) {
      applyDefaults(cachedDefaults);
    }
    const cachedRecipes = api.cachedRecipes();
    if (cachedRecipes) {
      applyRecipes(cachedRecipes);
    }
    const cachedLoras = api.cachedLoras();
    if (cachedLoras) {
      setLoraCollections(cachedLoras.lora_collections);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api
      .defaults(controller.signal)
      .then(applyDefaults)
      .catch((error) => {
        if (!controller.signal.aborted) {
          reportConfigurationLoadError(error);
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api
      .loras(controller.signal)
      .then((response) => {
        if (!controller.signal.aborted) {
          setLoraCollections(response.lora_collections);
        }
      })
      .catch(() => {
        // Non-fatal: the Studio stays usable without the LoRA catalog.
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api
      .recipes(controller.signal)
      .then(applyRecipes)
      .catch((error) => {
        if (!controller.signal.aborted) {
          reportRecipeLoadError(error);
        }
      });
    return () => controller.abort();
  }, []);

  return {
    defaults,
    setDefaults,
    setBaseOptions,
    options,
    recipes,
    setRecipes,
    recipesLoaded,
    defaultRecipeId,
    setDefaultRecipeId,
    originalRecipeId,
    setOriginalRecipeId,
    configurationError,
  };
}
