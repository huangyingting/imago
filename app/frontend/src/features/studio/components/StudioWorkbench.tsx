import type { FormEvent, ReactNode, Ref } from "react";

export function StudioWorkbench({
  children,
  formRef,
  onSubmit,
  inspectorOpen = true,
  feedOpen = true,
  feedEmpty = false,
  promptExpanded = false,
}: {
  children: ReactNode;
  formRef: Ref<HTMLFormElement>;
  onSubmit: (event: FormEvent) => void;
  inspectorOpen?: boolean;
  feedOpen?: boolean;
  feedEmpty?: boolean;
  promptExpanded?: boolean;
}) {
  return (
    <form
      className="composer"
      data-workbench="true"
      data-inspector-open={inspectorOpen ? "true" : "false"}
      data-feed-open={feedOpen ? "true" : "false"}
      data-feed-empty={feedEmpty ? "true" : "false"}
      data-prompt-expanded={promptExpanded ? "true" : "false"}
      ref={formRef}
      onSubmit={onSubmit}
      noValidate
    >
      {children}
    </form>
  );
}
