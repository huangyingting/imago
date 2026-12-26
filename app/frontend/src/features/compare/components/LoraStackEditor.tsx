import { ArrowDown, ArrowUp, Plus, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Select } from "../../../components/Select";
import { Tooltip } from "../../../components/Tooltip";
import { useI18n } from "../../../i18n";
import type { ComparisonLoraTarget } from "../../../types/api";
import { type ComparisonLoraDraft, categoryLabel, targetLabel } from "../domain";
import { HelpTip } from "./HelpTip";

export function LoraStackEditor({
  id,
  label,
  selections,
  loras,
  max,
  onChange,
}: {
  id: string;
  label: string;
  selections: ComparisonLoraDraft[];
  loras: ComparisonLoraTarget[];
  max: number;
  onChange: (value: ComparisonLoraDraft[]) => void;
}) {
  const { locale, t } = useI18n();
  const selected = useMemo(
    () =>
      selections.flatMap((selection) => {
        const target = loras.find((item) => item.id === selection.id);
        return target ? [{ selection, target }] : [];
      }),
    [loras, selections],
  );
  const available = useMemo(
    () =>
      loras.filter(
        (target) =>
          target.evaluation.status !== "invalid"
          && !selections.some((selection) => selection.id === target.id),
      ),
    [loras, selections],
  );
  const [candidate, setCandidate] = useState("");
  // Swap two shown members by id: ``selections`` may hold members this
  // editor does not show (a sweep hides the swept LoRA), so shown positions
  // are not positions in it.
  const move = (index: number, offset: -1 | 1) => {
    const from = selections.findIndex((item) => item.id === selected[index]!.selection.id);
    const to = selections.findIndex((item) => item.id === selected[index + offset]!.selection.id);
    const next = [...selections];
    [next[from], next[to]] = [next[to]!, next[from]!];
    onChange(next);
  };

  useEffect(() => {
    setCandidate((current) =>
      available.some((target) => target.id === current)
        ? current
        : (available[0]?.id ?? "")
    );
  }, [available]);

  const add = () => {
    const target = available.find((item) => item.id === candidate);
    if (!target || selections.length >= max) return;
    onChange([
      ...selections,
      { id: target.id, strength: target.default_strength },
    ]);
  };

  return (
    <div className="comparison-config-stack">
      <div className="field__label-row">
        <span className="comparison-field-label">
          <span>{label}</span>
          <HelpTip
            label={t(
              "LoRAs are applied in order at the fixed strengths shown here.",
            )}
          />
        </span>
        <small className="u-mono-meta">{selections.length}/{max}</small>
      </div>
      {selected.length > 0 && (
        <div className="surface-card surface-card--compact surface-card--flat comparison-stack" aria-label={label}>
          {selected.map(({ selection, target }, index) => (
            <div
              className="comparison-stack__member"
              data-fixed-strength
              key={target.id}
            >
              <span>
                <b>{index + 1}</b>
                <span>
                  <Tooltip label={targetLabel(target, locale)} placement="top">
                    <strong className="u-truncate">{targetLabel(target, locale)}</strong>
                  </Tooltip>
                  <small className="u-truncate">{categoryLabel(target.category, t)}</small>
                </span>
              </span>
              <input
                type="number"
                min={target.min_strength}
                max={target.max_strength}
                step={target.strength_step}
                value={selection.strength}
                aria-label={t("Strength for {label}", {
                  label: targetLabel(target, locale),
                })}
                onChange={(event) =>
                  onChange(
                    selections.map((item) =>
                      item.id === target.id
                        ? { ...item, strength: Number(event.target.value) }
                        : item
                    ),
                  )
                }
              />
              <span className="comparison-stack__actions">
                <Tooltip
                  label={t("Move {label} up", {
                    label: targetLabel(target, locale),
                  })}
                  placement="left"
                >
                  <button
                    type="button"
                    className="icon-button"
                    disabled={index === 0}
                    aria-label={t("Move {label} up", {
                      label: targetLabel(target, locale),
                    })}
                    onClick={() => move(index, -1)}
                  >
                    <ArrowUp size={13} aria-hidden="true" />
                  </button>
                </Tooltip>
                <Tooltip
                  label={t("Move {label} down", {
                    label: targetLabel(target, locale),
                  })}
                  placement="left"
                >
                  <button
                    type="button"
                    className="icon-button"
                    disabled={index === selected.length - 1}
                    aria-label={t("Move {label} down", {
                      label: targetLabel(target, locale),
                    })}
                    onClick={() => move(index, 1)}
                  >
                    <ArrowDown size={13} aria-hidden="true" />
                  </button>
                </Tooltip>
                <Tooltip
                  label={t("Remove {label}", {
                    label: targetLabel(target, locale),
                  })}
                  placement="left"
                >
                  <button
                    type="button"
                    className="icon-button"
                    aria-label={t("Remove {label}", {
                      label: targetLabel(target, locale),
                    })}
                    onClick={() =>
                      onChange(
                        selections.filter((item) => item.id !== target.id),
                      )
                    }
                  >
                    <Trash2 size={13} aria-hidden="true" />
                  </button>
                </Tooltip>
              </span>
            </div>
          ))}
        </div>
      )}
      {selections.length < max && available.length > 0 && (
        <div className="comparison-stack__add">
          <Select
            id={`${id}-add-lora`}
            value={candidate}
            onChange={setCandidate}
            compact
            options={available.map((target) => ({
              value: target.id,
              label: targetLabel(target, locale),
              hint: categoryLabel(target.category, t),
            }))}
          />
          <Tooltip label={t("Add LoRA")} placement="left">
            <button
              type="button"
              className="icon-button comparison-stack__add-button"
              aria-label={t("Add LoRA")}
              onClick={add}
            >
              <Plus size={15} aria-hidden="true" />
            </button>
          </Tooltip>
        </div>
      )}
      {selections.length === 0 && (
        <small className="field__hint">{t("No LoRA")}</small>
      )}
    </div>
  );
}
