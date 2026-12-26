import type {
  BulkDeleteResponse,
  FavoriteResponse,
  GenerationData,
  ImageDescriptionResponse,
  ImageFilters,
  ImageId,
  ImageResponse,
  ImagesResponse,
  RegionCapabilitiesResponse,
  RegionDetectRequest,
  RegionDetectResponse,
  RegionRedrawRequest,
  RegionRedrawResponse,
  RegionSaveRequest,
  RegionSaveResponse,
  RegionSegmentRequest,
  RegionSegmentResponse,
  TrashListResponse,
  TrashPurgeResponse,
  TrashRestoreResponse,
} from "../../types/api";
import { serializeExactJson } from "../decoders";
import { paginatedPath, requestJson, responseError } from "./client";

export const galleryApi = {
  images(
    limit = 50,
    cursor?: string | null,
    signal?: AbortSignal,
    filters: ImageFilters = {},
  ): Promise<ImagesResponse> {
    return requestJson(
      paginatedPath("/v1/images", limit, cursor, {
        q: filters.query?.trim() || undefined,
        origin: filters.origin,
        favorite: filters.favorite ? "true" : undefined,
      }),
      { signal },
    );
  },

  setFavorite(
    imageId: ImageId,
    favorite: boolean,
    signal?: AbortSignal,
  ): Promise<FavoriteResponse> {
    return requestJson(`/v1/images/${encodeURIComponent(imageId)}/favorite`, {
      method: favorite ? "PUT" : "DELETE",
      signal,
    });
  },

  resolveImage(
    path: string,
    signal?: AbortSignal,
  ): Promise<ImageResponse> {
    const search = new URLSearchParams({ path });
    return requestJson(`/v1/images/resolve?${search.toString()}`, { signal });
  },

  describeImage(
    image: Blob,
    signal?: AbortSignal,
  ): Promise<ImageDescriptionResponse> {
    return requestJson("/v1/images/describe", {
      method: "POST",
      headers: { "Content-Type": image.type },
      body: image,
      signal,
    });
  },

  describeCatalogImage(
    id: ImageId,
    signal?: AbortSignal,
  ): Promise<ImageDescriptionResponse> {
    return requestJson(`/v1/images/${encodeURIComponent(id)}/describe`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
    });
  },

  generationData(
    url: string,
    signal?: AbortSignal,
  ): Promise<GenerationData> {
    return requestJson(url, { signal });
  },

  async fetchImageBlob(url: string, signal?: AbortSignal): Promise<Blob> {
    const response = await fetch(url, { signal });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    return response.blob();
  },

  async deleteImage(id: ImageId, signal?: AbortSignal): Promise<void> {
    await requestJson<undefined>(`/v1/images/${encodeURIComponent(id)}`, {
      method: "DELETE",
      signal,
    });
  },

  deleteImages(
    ids: ImageId[],
    signal?: AbortSignal,
  ): Promise<BulkDeleteResponse> {
    return requestJson("/v1/images/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
      signal,
    });
  },

  trash(signal?: AbortSignal): Promise<TrashListResponse> {
    return requestJson("/v1/trash", { signal });
  },

  restoreTrash(ids: string[], signal?: AbortSignal): Promise<TrashRestoreResponse> {
    return requestJson("/v1/trash/restore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
      signal,
    });
  },

  purgeTrash(ids: string[], signal?: AbortSignal): Promise<TrashPurgeResponse> {
    return requestJson("/v1/trash/purge", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
      signal,
    });
  },

  emptyTrash(signal?: AbortSignal): Promise<{ purged: number }> {
    return requestJson("/v1/trash/empty", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
    });
  },

  async archiveImages(ids: ImageId[], signal?: AbortSignal): Promise<Blob> {
    const response = await fetch("/v1/images/archive", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids }),
      credentials: "same-origin",
      signal,
    });
    if (!response.ok) {
      throw await responseError(response);
    }
    return response.blob();
  },

  regionCapabilities(
    signal?: AbortSignal,
  ): Promise<RegionCapabilitiesResponse> {
    return requestJson("/v1/regions/capabilities", { signal });
  },

  detectRegions(
    payload: RegionDetectRequest,
    signal?: AbortSignal,
  ): Promise<RegionDetectResponse> {
    return requestJson("/v1/regions/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  },

  segmentRegion(
    payload: RegionSegmentRequest,
    signal?: AbortSignal,
  ): Promise<RegionSegmentResponse> {
    return requestJson("/v1/regions/segment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  },

  redrawRegions(
    payload: RegionRedrawRequest,
    signal?: AbortSignal,
  ): Promise<RegionRedrawResponse> {
    return requestJson("/v1/regions/redraw", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: serializeExactJson(payload),
      signal,
    });
  },

  saveRedraw(
    payload: RegionSaveRequest,
    signal?: AbortSignal,
  ): Promise<RegionSaveResponse> {
    return requestJson("/v1/regions/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  },
};
