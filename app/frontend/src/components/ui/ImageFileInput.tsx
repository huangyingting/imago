import { forwardRef, type InputHTMLAttributes } from "react";

/** The image types every upload endpoint accepts. */
export const IMAGE_UPLOAD_TYPES = "image/png,image/jpeg,image/webp";

type ImageFileInputProps = Omit<InputHTMLAttributes<HTMLInputElement>, "type" | "accept" | "onChange"> & {
  /** The chosen files; the input then clears so the same file can be picked again. */
  onFiles: (files: FileList) => void;
};

/** A file input for the image types uploads accept. */
export const ImageFileInput = forwardRef<HTMLInputElement, ImageFileInputProps>(
  function ImageFileInput({ onFiles, className = "sr-only", ...props }, ref) {
    return (
      <input
        {...props}
        ref={ref}
        className={className}
        type="file"
        accept={IMAGE_UPLOAD_TYPES}
        onChange={(event) => {
          const files = event.currentTarget.files;
          if (files && files.length > 0) onFiles(files);
          event.currentTarget.value = "";
        }}
      />
    );
  },
);
