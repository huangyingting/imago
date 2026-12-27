import { translate } from "../i18n";

interface ApiErrorPayload {
  error?: {
    code?: unknown;
    message?: unknown;
  };
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly payload: unknown;

  constructor(
    message: string,
    options: {
      status: number;
      code: string;
      payload?: unknown;
    },
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status;
    this.code = options.code;
    this.payload = options.payload;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function parseApiError(
  status: number,
  statusText: string,
  payload: unknown,
): ApiError {
  const body = isRecord(payload) ? (payload as ApiErrorPayload) : undefined;
  const nested = body?.error;
  const code =
    nested && typeof nested.code === "string" && nested.code.trim()
      ? nested.code
      : "http_error";
  const message =
    nested && typeof nested.message === "string" && nested.message.trim()
      ? nested.message
      : statusText || `Request failed with status ${status}`;

  return new ApiError(message, { status, code, payload });
}

export function errorMessage(error: unknown, locale = "en-US"): string {
  const catalog = locale.toLowerCase().startsWith("zh") ? "zh-CN" : "en-US";
  if (error instanceof ApiError) {
    // The service names the deployment pause by code; its English message
    // would otherwise reach a Chinese interface untranslated.
    if (error.code === "deployment_in_progress") {
      return translate(catalog, "Imago is installing an update. Try again in a minute.");
    }
    if (error.code === "invalid_response") {
      return translate(catalog, "The service returned an invalid JSON response.");
    }
    if (
      error.code === "http_error" &&
      error.message === `Request failed with status ${error.status}`
    ) {
      return translate(catalog, "Request failed with status {status}", {
        status: error.status,
      });
    }
    return error.message;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return translate(catalog, "Something went wrong. Please try again.");
}

/** True for the rejection of a request whose AbortSignal fired. */
export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}
