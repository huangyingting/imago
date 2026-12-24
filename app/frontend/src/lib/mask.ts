/**
 * Edit masks: opaque white-on-black canvases where white marks the area a
 * redraw changes. Painting, clearing, inverting, history and the tinted
 * overlay are shared by every mask editor.
 */
import { type CanvasRect, copyCanvas, newCanvas, strokeRect } from "./canvas";

/** Channel value above which a mask pixel counts as painted. */
export const MASK_THRESHOLD = 16;

function context(mask: HTMLCanvasElement): CanvasRenderingContext2D | null {
  return mask.getContext("2d", { willReadFrequently: true });
}

/** A blank (all-black) mask of ``width`` x ``height``. */
export function newMask(width: number, height: number): HTMLCanvasElement {
  const mask = newCanvas(width, height);
  clearMask(mask);
  return mask;
}

/** Paint the whole mask black: nothing selected. */
export function clearMask(mask: HTMLCanvasElement): void {
  const ctx = context(mask);
  if (!ctx) return;
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, mask.width, mask.height);
}

/** Swap painted and unpainted areas: white minus each pixel, in one draw. */
export function invertMask(mask: HTMLCanvasElement): void {
  const ctx = context(mask);
  if (!ctx) return;
  ctx.save();
  ctx.globalCompositeOperation = "difference";
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, mask.width, mask.height);
  ctx.restore();
}

/** Paint (or with ``erase`` unpaint) a round brush segment of ``width``
 * pixels; returns the rectangle it changed. */
export function paintMaskStroke(
  mask: HTMLCanvasElement,
  from: { x: number; y: number },
  to: { x: number; y: number },
  width: number,
  erase: boolean,
): CanvasRect {
  const ctx = context(mask);
  if (ctx) {
    const color = erase ? "#000000" : "#ffffff";
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(to.x, to.y, width / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  return strokeRect(from, to, width);
}

/** Whether any pixel of the mask is painted. */
export function maskHasPaint(mask: HTMLCanvasElement | null): boolean {
  if (!mask || mask.width <= 0 || mask.height <= 0) return false;
  const ctx = context(mask);
  if (!ctx) return false;
  // One 32-bit word per pixel: red in the low byte, then green and blue.
  const words = new Uint32Array(ctx.getImageData(0, 0, mask.width, mask.height).data.buffer);
  for (let i = 0; i < words.length; i++) {
    const word = words[i];
    if (
      (word & 0xff) > MASK_THRESHOLD
      || ((word >>> 8) & 0xff) > MASK_THRESHOLD
      || ((word >>> 16) & 0xff) > MASK_THRESHOLD
    ) {
      return true;
    }
  }
  return false;
}

/** A copy of the mask with every pixel fully painted or fully clear. */
export function binaryMask(mask: HTMLCanvasElement): HTMLCanvasElement {
  const out = newCanvas(mask.width, mask.height);
  const source = context(mask);
  const target = out.getContext("2d");
  if (!source || !target) return out;
  const image = source.getImageData(0, 0, mask.width, mask.height);
  const words = new Uint32Array(image.data.buffer);
  for (let i = 0; i < words.length; i++) {
    words[i] = (words[i] & 0xff) > MASK_THRESHOLD ? 0xffffffff : 0xff000000;
  }
  target.putImageData(image, 0, 0);
  return out;
}

/**
 * Write ``rect`` (all of ``target`` by default) of ``target`` as ``rgb``
 * wherever the ``mask`` is painted, at up to ``maxAlpha``. Only the
 * rectangle is read and written, so a brush segment costs a few thousand
 * pixels instead of the whole canvas.
 */
export function tintMask(
  mask: CanvasRenderingContext2D,
  target: CanvasRenderingContext2D,
  rgb: readonly [number, number, number],
  maxAlpha: number,
  rect?: CanvasRect,
): void {
  const { width, height } = target.canvas;
  const left = Math.max(0, Math.floor(rect?.x ?? 0));
  const top = Math.max(0, Math.floor(rect?.y ?? 0));
  const right = Math.min(width, Math.ceil(rect ? rect.x + rect.width : width));
  const bottom = Math.min(height, Math.ceil(rect ? rect.y + rect.height : height));
  if (right <= left || bottom <= top) return;
  const source = new Uint32Array(mask.getImageData(left, top, right - left, bottom - top).data.buffer);
  const tint = target.createImageData(right - left, bottom - top);
  const out = new Uint32Array(tint.data.buffer);
  // Each mask value's tinted pixel, as one 32-bit word (alpha in the high byte).
  const lookup = new Uint32Array(256);
  for (let value = MASK_THRESHOLD + 1; value < 256; value++) {
    lookup[value] = ((Math.round((value / 255) * maxAlpha) << 24) | (rgb[2] << 16) | (rgb[1] << 8) | rgb[0]) >>> 0;
  }
  for (let i = 0; i < source.length; i++) {
    out[i] = lookup[source[i] & 0xff];
  }
  target.putImageData(tint, left, top);
}

/** A tinted copy of a mask kept between repaints: ``update`` re-tints only
 * the changed rectangle (all of it when the mask changed size) and returns
 * the canvas to draw over the image. */
export class MaskOverlay {
  private canvas: HTMLCanvasElement | null = null;

  constructor(
    private readonly rgb: readonly [number, number, number],
    private readonly maxAlpha: number,
  ) {}

  update(mask: HTMLCanvasElement, rect?: CanvasRect): HTMLCanvasElement | null {
    let overlay = this.canvas;
    if (!overlay || overlay.width !== mask.width || overlay.height !== mask.height) {
      overlay = this.canvas = newCanvas(mask.width, mask.height);
      rect = undefined;
    }
    const maskCtx = context(mask);
    const overlayCtx = overlay.getContext("2d");
    if (!maskCtx || !overlayCtx) return null;
    tintMask(maskCtx, overlayCtx, this.rgb, this.maxAlpha, rect);
    return overlay;
  }

  /** Forget the overlay; the next update tints the whole mask. */
  reset(): void {
    this.canvas = null;
  }
}

/** Up to ``limit`` earlier states of a mask, newest last. */
export class MaskHistory {
  private readonly snapshots: HTMLCanvasElement[] = [];

  constructor(private readonly limit: number) {}

  get size(): number {
    return this.snapshots.length;
  }

  /** Remember the mask as it is now. */
  push(mask: HTMLCanvasElement): void {
    this.snapshots.push(copyCanvas(mask));
    if (this.snapshots.length > this.limit) this.snapshots.shift();
  }

  /** Put the mask back as it last was; false when there is no history. */
  restore(mask: HTMLCanvasElement): boolean {
    const previous = this.snapshots.pop();
    const ctx = context(mask);
    if (!previous || !ctx) return false;
    ctx.drawImage(previous, 0, 0);
    return true;
  }

  clear(): void {
    this.snapshots.length = 0;
  }
}
