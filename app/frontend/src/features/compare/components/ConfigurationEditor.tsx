import { Trash2 } from "lucide-react";
import { Select } from "../../../components/ui/Select";
import { Field, IconButton } from "../../../components/ui";
import { useI18n } from "../../../i18n";
import type { ComparisonLoraTarget } from "../../../types/api";
import type { ComparisonLoraDraft } from "../domain";
import { LoraStackEditor } from "./LoraStackEditor";

export function ConfigurationEditor({
  id,
  title,
  badge,
  model,
  models,
  loras,
  availableLoras,
  maxLoras,
  onModelChange,
  onLorasChange,
  onRemove,
}: {
  id: string;
  title: string;
  badge: string;
  model: string;
  models: string[];
  loras: ComparisonLoraDraft[];
  availableLoras: ComparisonLoraTarget[];
  maxLoras: number;
  onModelChange: (value: string) => void;
  onLorasChange: (value: ComparisonLoraDraft[]) => void;
  onRemove?: () => void;
}) {
  const { t } = useI18n();
  return (
    <section
      id={id}
      className="surface-card surface-card--compact comparison-config-card grid gap-[7px] min-w-0 p-[7px]"
      aria-labelledby={`${id}-title`}
    >
      <header className="flex items-center gap-1.5">
        <b className="grid size-5 place-items-center text-paper bg-ink rounded-full font-mono text-2xs" aria-hidden="true">{badge}</b>
        <strong id={`${id}-title`} className="flex-1 min-w-0 text-2xs">{title}</strong>
        {onRemove && (
          <IconButton
            size="xs"
            className="text-muted flex-none ml-auto"
            tooltipPlacement="left"
            label={t("Remove configuration {label}", { label: badge })}
            onClick={onRemove}
          >
            <Trash2 size={13} aria-hidden="true" />
          </IconButton>
        )}
      </header>
      <Field id={`${id}-model`} label={t("Model")}>
        <Select
          id={`${id}-model`}
          value={model}
          onChange={onModelChange}
          compact
          disabled={!models.length}
          options={models.map((item) => ({ value: item, label: item }))}
        />
      </Field>
      <LoraStackEditor
        id={id}
        label={t("LoRA stack")}
        selections={loras}
        loras={availableLoras}
        max={maxLoras}
        onChange={onLorasChange}
      />
    </section>
  );
}
