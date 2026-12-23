/** Canvas helpers the image editors share. */

export interface CanvasRect {
  x: number;
  y: number;
  width: number;
  height: number;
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

/** The rectangle a round stroke of ``width`` from ``from`` to ``to`` covers,
 * with a pixel of antialiasing to spare: all a brush segment repaints. */
export function strokeRect(
  from: { x: number; y: number },
  to: { x: number; y: number },
  width: number,
): CanvasRect {
  const reach = width / 2 + 2;
  return {
    x: Math.min(from.x, to.x) - reach,
    y: Math.min(from.y, to.y) - reach,
    width: Math.abs(to.x - from.x) + 2 * reach,
    height: Math.abs(to.y - from.y) + 2 * reach,
  };
}
