import { Trash2 } from "lucide-react";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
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
      className="surface-card surface-card--compact comparison-config-card"
      aria-labelledby={`${id}-title`}
    >
      <header>
        <b aria-hidden="true">{badge}</b>
        <strong id={`${id}-title`}>{title}</strong>
        {onRemove && (
          <Tooltip
            label={t("Remove configuration {label}", { label: badge })}
            placement="left"
          >
            <button
              type="button"
              className="icon-button comparison-config-card__remove"
              aria-label={t("Remove configuration {label}", { label: badge })}
              onClick={onRemove}
            >
              <Trash2 size={13} aria-hidden="true" />
            </button>
          </Tooltip>
        )}
      </header>
      <div className="field">
        <label htmlFor={`${id}-model`}>{t("Model")}</label>
        <Select
          id={`${id}-model`}
          value={model}
          onChange={onModelChange}
          compact
          disabled={!models.length}
          options={models.map((item) => ({ value: item, label: item }))}
        />
      </div>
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
