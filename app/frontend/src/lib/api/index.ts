import { ApiError, errorMessage, isAbortError, parseApiError } from "../apiErrors";
import { exactSeed, parseApiJson, serializeExactJson } from "../decoders";
import {
  clearDefaultsSnapshot,
  invalidateRecipeConfiguration,
  invalidateStudioConfiguration,
  readDefaultsSnapshot,
} from "./client";
import { accessTokensApi } from "./accessTokens";
import { authApi } from "./auth";
import { comparisonsApi } from "./comparisons";
import { editApi } from "./edit";
import { galleryApi } from "./gallery";
import { jobsApi } from "./jobs";
import { studioApi } from "./studio";
import { workflowsApi } from "./workflows";

export {
  accessTokensApi,
  ApiError,
  authApi,
  clearDefaultsSnapshot,
  comparisonsApi,
  editApi,
  errorMessage,
  exactSeed,
  galleryApi,
  invalidateRecipeConfiguration,
  invalidateStudioConfiguration,
  isAbortError,
  jobsApi,
  parseApiError,
  parseApiJson,
  readDefaultsSnapshot,
  serializeExactJson,
  studioApi,
  workflowsApi,
};

export const api = {
  ...studioApi,
  ...jobsApi,
  ...galleryApi,
  ...editApi,
  ...workflowsApi,
  ...comparisonsApi,
  ...accessTokensApi,
  ...authApi,
};
