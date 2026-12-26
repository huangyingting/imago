/** Canvas helpers the image editors share. */

export interface CanvasRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** Project a viewport pointer position into normalized [0,1] and canvas pixel coordinates. */
export function canvasPointerCoords(
  canvas: HTMLCanvasElement | null,
  clientX: number,
  clientY: number,
): { nx: number; ny: number; x: number; y: number } | null {
  if (!canvas) return null;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
  return {
    nx,
    ny,
    x: nx * canvas.width,
    y: ny * canvas.height,
  };
}

export function newCanvas(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

/** A copy of ``canvas`` drawn on the GPU, without reading its pixels back:
 * an undo snapshot that costs no ``getImageData``. */
export function copyCanvas(canvas: HTMLCanvasElement): HTMLCanvasElement {
  const copy = newCanvas(canvas.width, canvas.height);
  copy.getContext("2d")?.drawImage(canvas, 0, 0);
  return copy;
}

/** The whole-pixel rectangle a round stroke of ``width`` from ``from`` to
 * ``to`` covers, with a pixel of antialiasing to spare: all a brush segment
 * repaints. Whole pixels keep a clip to it from blending its edges twice. */
export function strokeRect(
  from: { x: number; y: number },
  to: { x: number; y: number },
  width: number,
): CanvasRect {
  const reach = width / 2 + 2;
  const left = Math.floor(Math.min(from.x, to.x) - reach);
  const top = Math.floor(Math.min(from.y, to.y) - reach);
  return {
    x: left,
    y: top,
    width: Math.ceil(Math.max(from.x, to.x) + reach) - left,
    height: Math.ceil(Math.max(from.y, to.y) + reach) - top,
  };
}

/** The image at ``src``, loaded for drawing into a canvas that stays
 * readable (anonymous CORS). */
export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image"));
    img.src = src;
  });
}

/** ``canvas`` as a PNG, compressed off the main thread. */
export function canvasPngBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (result) => (result ? resolve(result) : reject(new Error("Could not encode PNG."))),
      "image/png",
    );
  });
}

/** ``canvas`` as a PNG data URL, encoded off the main thread where
 * ``toDataURL`` would block the page. */
export async function canvasPngDataUrl(canvas: HTMLCanvasElement): Promise<string> {
  const blob = await canvasPngBlob(canvas);
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error ?? new Error("Could not read PNG."));
    reader.readAsDataURL(blob);
  });
}
