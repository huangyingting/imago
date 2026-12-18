import { Children, type FormEvent, type ReactNode, type Ref } from "react";

export function StudioWorkbench({ children, formRef, onSubmit }: {
  children: ReactNode;
  formRef: Ref<HTMLFormElement>;
  onSubmit: (event: FormEvent) => void;
}) {
  const [canvas, inspector] = Children.toArray(children);
  return <form className="composer" data-workbench="true" ref={formRef} onSubmit={onSubmit} noValidate>
    {canvas}
    {inspector}
  </form>;
}
