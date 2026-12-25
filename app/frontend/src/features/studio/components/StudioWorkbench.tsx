import { Children, type FormEvent, type ReactNode, type Ref } from "react";

export function StudioWorkbench({ children, formRef, onSubmit, inspectorOpen = true }: {
  children: ReactNode;
  formRef: Ref<HTMLFormElement>;
  onSubmit: (event: FormEvent) => void;
  inspectorOpen?: boolean;
}) {
  const [canvas, inspector] = Children.toArray(children);
  return (
    <form
      className="composer"
      data-workbench="true"
      data-inspector-open={inspectorOpen ? "true" : "false"}
      ref={formRef}
      onSubmit={onSubmit}
      noValidate
    >
      {canvas}
      {inspector}
    </form>
  );
}
