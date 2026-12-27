import { type DragEvent, useState } from "react";

/** A drop target for files: whether a drag hovers it, and the handlers to
 * spread on the element. ``onFiles`` receives a drop's files; while
 * ``accepts`` is false the element ignores drags. */
export function useDropZone(onFiles: (files: FileList) => void, accepts = true) {
  const [dragActive, setDragActive] = useState(false);
  return {
    dragActive,
    dropHandlers: {
      onDragOver(event: DragEvent<HTMLElement>) {
        if (!accepts) return;
        event.preventDefault();
        if (!dragActive) setDragActive(true);
      },
      onDragLeave(event: DragEvent<HTMLElement>) {
        if (event.currentTarget === event.target) setDragActive(false);
      },
      onDrop(event: DragEvent<HTMLElement>) {
        event.preventDefault();
        setDragActive(false);
        if (event.dataTransfer.files?.length) onFiles(event.dataTransfer.files);
      },
    },
  };
}
