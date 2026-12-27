import { ArrowDown, ArrowUp, Plus, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Select } from "../../../components/ui/Select";
import { useI18n } from "../../../i18n";
import type { ComparisonLoraTarget } from "../../../types/api";
import { type ComparisonLoraDraft, categoryLabel, targetLabel } from "../domain";
import { HelpTip, IconButton, LoraStack } from "../../../components/ui";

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
    <div className="min-w-0">
      <div className="field__label-row">
        <span className="comparison-field-label flex items-center gap-[5px] min-w-0">
          <span>{label}</span>
          <HelpTip
            label={t(
              "LoRAs are applied in order at the fixed strengths shown here.",
            )}
          />
        </span>
        <small className="u-mono-meta">{selections.length}/{max}</small>
      </div>
      <LoraStack
        variant="number"
        ariaLabel={label}
        emptyText={selections.length === 0 ? t("No LoRA") : undefined}
        items={selected.map(({ selection, target }, index) => ({
          id: target.id,
          label: targetLabel(target, locale),
          subtitle: categoryLabel(target.category, t),
          strength: selection.strength,
          min: target.min_strength,
          max: target.max_strength,
          step: target.strength_step,
          strengthAriaLabel: t("Strength for {label}", {
            label: targetLabel(target, locale),
          }),
          onStrengthChange: (strength) =>
            onChange(
              selections.map((item) =>
                item.id === target.id ? { ...item, strength } : item,
              ),
            ),
          actions: (
            <>
              <IconButton
                variant="quiet"
                size="xs"
                className="disabled:opacity-[0.22]"
                disabled={index === 0}
                tooltipPlacement="left"
                label={t("Move {label} up", {
                  label: targetLabel(target, locale),
                })}
                onClick={() => move(index, -1)}
              >
                <ArrowUp size={13} aria-hidden="true" />
              </IconButton>
              <IconButton
                variant="quiet"
                size="xs"
                className="disabled:opacity-[0.22]"
                disabled={index === selected.length - 1}
                tooltipPlacement="left"
                label={t("Move {label} down", {
                  label: targetLabel(target, locale),
                })}
                onClick={() => move(index, 1)}
              >
                <ArrowDown size={13} aria-hidden="true" />
              </IconButton>
              <IconButton
                variant="quiet"
                size="xs"
                tooltipPlacement="left"
                label={t("Remove {label}", {
                  label: targetLabel(target, locale),
                })}
                onClick={() =>
                  onChange(
                    selections.filter((item) => item.id !== target.id),
                  )
                }
              >
                <Trash2 size={13} aria-hidden="true" />
              </IconButton>
            </>
          ),
        }))}
        addControl={
          selections.length < max && available.length > 0 ? (
            <div className="grid grid-cols-[minmax(0,1fr)_auto] gap-[5px] mt-[5px]">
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
              <IconButton
                className="size-8"
                tooltipPlacement="left"
                label={t("Add LoRA")}
                onClick={add}
              >
                <Plus size={15} aria-hidden="true" />
              </IconButton>
            </div>
          ) : undefined
        }
      />
    </div>
  );
}
