import { Plus, Trash2 } from "lucide-react";
import type { Dispatch, SetStateAction } from "react";

import { Select } from "../../../components/Select";
import { useI18n } from "../../../i18n";
import type {
  WorkflowExecutionMode,
  WorkflowVariableKind,
} from "../../../types/api";
import { ShotAspectSelect } from "./ShotAspectSelect";
import type { ShotDraft, SlotDraft, VariableDraft } from "./templateEditorDraft";

interface TemplateEditorSectionsProps {
  executionMode: WorkflowExecutionMode;
  slots: SlotDraft[];
  setSlots: Dispatch<SetStateAction<SlotDraft[]>>;
  variables: VariableDraft[];
  setVariables: Dispatch<SetStateAction<VariableDraft[]>>;
  shots: ShotDraft[];
  setShots: Dispatch<SetStateAction<ShotDraft[]>>;
  roleChoices: string[];
  maxSlotItems: number;
}

export function TemplateEditorSections({
  executionMode,
  slots,
  setSlots,
  variables,
  setVariables,
  shots,
  setShots,
  roleChoices,
  maxSlotItems,
}: TemplateEditorSectionsProps) {
  const { t } = useI18n();
  return (
    <>
          <section className="surface-card surface-card--compact surface-card--flat gap-2.5 p-3">
            <div className="workflow-editor__section-head flex items-center justify-between">
              <h3 className="m-0 text-base text-ink">{t("Photo slots")}</h3>
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={() =>
                  setSlots((prev) => [
                    ...prev,
                    {
                      key: `ref_${prev.length + 1}`,
                      label: `Reference ${prev.length + 1}`,
                      role: roleChoices[1] ?? roleChoices[0] ?? "reference",
                      overflow_role: "",
                      required: false,
                      multiple: false,
                      max_items: 1,
                      mask: false,
                      fallback_text: "the reference",
                      description: "",
                    },
                  ])
                }
              >
                <Plus size={14} aria-hidden="true" />
                <span>{t("Add slot")}</span>
              </button>
            </div>

            <div className="surface-stack gap-2.5">
              {slots.map((slot, index) => (
                <div className="surface-card surface-card--compact gap-2 p-2.5" key={`${slot.key}-${index}`}>
                  <div className="grid grid-cols-3 gap-2 max-desktop:grid-cols-1">
                    <label className="field gap-1 text-xs text-ink-soft">
                      <span>{t("Slot key")}</span>
                      <input
                        type="text"
                        value={slot.key}
                        onChange={(event) =>
                          setSlots((prev) =>
                            prev.map((item, i) =>
                              i === index ? { ...item, key: event.target.value } : item,
                            ),
                          )
                        }
                      />
                    </label>
                    <label className="field gap-1 text-xs text-ink-soft">
                      <span>{t("Slot label")}</span>
                      <input
                        type="text"
                        value={slot.label}
                        onChange={(event) =>
                          setSlots((prev) =>
                            prev.map((item, i) =>
                              i === index ? { ...item, label: event.target.value } : item,
                            ),
                          )
                        }
                      />
                    </label>
                    <div className="field gap-1 text-xs text-ink-soft">
                      <span>{t("Role")}</span>
                      <Select
                        compact
                        ariaLabel={t("Role")}
                        value={slot.role}
                        options={roleChoices.map((role) => ({
                          value: role,
                          label: role,
                        }))}
                        onChange={(next) =>
                          setSlots((prev) =>
                            prev.map((item, i) =>
                              i === index ? { ...item, role: next } : item,
                            ),
                          )
                        }
                      />
                    </div>
                  </div>
                  <div className="flex items-center gap-3 flex-wrap">
                    <label className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer">
                      <input
                        type="checkbox"
                        checked={slot.required}
                        onChange={(event) =>
                          setSlots((prev) =>
                            prev.map((item, i) =>
                              i === index ? { ...item, required: event.target.checked } : item,
                            ),
                          )
                        }
                      />
                      <span>{t("Required")}</span>
                    </label>
                    <label className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer">
                      <input
                        type="checkbox"
                        checked={slot.multiple}
                        onChange={(event) =>
                          setSlots((prev) =>
                            prev.map((item, i) =>
                              i === index
                                ? {
                                    ...item,
                                    multiple: event.target.checked,
                                    max_items: event.target.checked
                                      ? Math.max(2, item.max_items)
                                      : 1,
                                  }
                                : item,
                            ),
                          )
                        }
                      />
                      <span>{t("Multiple photos")}</span>
                    </label>
                    {slot.multiple && (
                      <label className="workflow-inline-num inline-flex items-center gap-1.5 text-xs text-ink-soft">
                        <span>{t("Max")}</span>
                        <input
                          className="field-control field-control--compact w-[68px]"
                          type="number"
                          min={1}
                          max={maxSlotItems}
                          value={slot.max_items}
                          onChange={(event) =>
                            setSlots((prev) =>
                              prev.map((item, i) =>
                                i === index
                                  ? {
                                      ...item,
                                      max_items:
                                        Number.parseInt(event.target.value, 10) || 1,
                                    }
                                  : item,
                              ),
                            )
                          }
                        />
                      </label>
                    )}
                    {slots.length > 1 && (
                      <button
                        type="button"
                        className="icon-button"
                        aria-label={t("Remove slot")}
                        onClick={() =>
                          setSlots((prev) => prev.filter((_, i) => i !== index))
                        }
                      >
                        <Trash2 size={14} aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="surface-card surface-card--compact surface-card--flat gap-2.5 p-3">
            <div className="workflow-editor__section-head flex items-center justify-between">
              <h3 className="m-0 text-base text-ink">{t("Template variables")}</h3>
              <button
                type="button"
                className="button button--secondary button--small"
                onClick={() =>
                  setVariables((prev) => [
                    ...prev,
                    {
                      key: `option_${prev.length + 1}`,
                      label: `Option ${prev.length + 1}`,
                      kind: "text",
                      default: "",
                      optionsText: "",
                      placeholder: "",
                      description: "",
                      required: false,
                    },
                  ])
                }
              >
                <Plus size={14} aria-hidden="true" />
                <span>{t("Add variable")}</span>
              </button>
            </div>

            {variables.length > 0 && (
              <div className="surface-stack gap-2.5">
                {variables.map((variable, index) => (
                  <div
                    className="surface-card surface-card--compact gap-2 p-2.5"
                    key={`${variable.key}-${index}`}
                  >
                    <div className="grid grid-cols-3 gap-2 max-desktop:grid-cols-1">
                      <label className="field gap-1 text-xs text-ink-soft">
                        <span>{t("Variable key")}</span>
                        <input
                          type="text"
                          value={variable.key}
                          onChange={(event) =>
                            setVariables((prev) =>
                              prev.map((item, i) =>
                                i === index
                                  ? { ...item, key: event.target.value }
                                  : item,
                              ),
                            )
                          }
                        />
                      </label>
                      <label className="field gap-1 text-xs text-ink-soft">
                        <span>{t("Variable label")}</span>
                        <input
                          type="text"
                          value={variable.label}
                          onChange={(event) =>
                            setVariables((prev) =>
                              prev.map((item, i) =>
                                i === index
                                  ? { ...item, label: event.target.value }
                                  : item,
                              ),
                            )
                          }
                        />
                      </label>
                      <div className="field gap-1 text-xs text-ink-soft">
                        <span>{t("Input type")}</span>
                        <Select
                          compact
                          ariaLabel={t("Input type")}
                          value={variable.kind}
                          options={[
                            { value: "text", label: t("Text") },
                            { value: "select", label: t("Choice list") },
                          ]}
                          onChange={(next) =>
                            setVariables((prev) =>
                              prev.map((item, i) =>
                                i === index
                                  ? {
                                      ...item,
                                      kind: next as WorkflowVariableKind,
                                    }
                                  : item,
                              ),
                            )
                          }
                        />
                      </div>
                    </div>
                    <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
                      <label className="field gap-1 text-xs text-ink-soft">
                        <span>{t("Default value")}</span>
                        <input
                          type="text"
                          value={variable.default}
                          onChange={(event) =>
                            setVariables((prev) =>
                              prev.map((item, i) =>
                                i === index
                                  ? { ...item, default: event.target.value }
                                  : item,
                              ),
                            )
                          }
                        />
                      </label>
                      {variable.kind === "select" ? (
                        <label className="field gap-1 text-xs text-ink-soft">
                          <span>{t("Choices (one per line: Label | prompt value)")}</span>
                          <textarea
                            rows={3}
                            value={variable.optionsText}
                            placeholder={t("Studio white | clean bright studio white backdrop\nWarm wood | warm natural oak wood table")}
                            onChange={(event) =>
                              setVariables((prev) =>
                                prev.map((item, i) =>
                                  i === index
                                    ? {
                                        ...item,
                                        optionsText: event.target.value,
                                      }
                                    : item,
                                ),
                              )
                            }
                          />
                        </label>
                      ) : (
                        <label className="field gap-1 text-xs text-ink-soft">
                          <span>{t("Placeholder")}</span>
                          <input
                            type="text"
                            value={variable.placeholder}
                            onChange={(event) =>
                              setVariables((prev) =>
                                prev.map((item, i) =>
                                  i === index
                                    ? {
                                        ...item,
                                        placeholder: event.target.value,
                                      }
                                    : item,
                                ),
                              )
                            }
                          />
                        </label>
                      )}
                    </div>
                    <div className="flex items-center gap-3 flex-wrap">
                      <label className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer">
                        <input
                          type="checkbox"
                          checked={variable.required}
                          onChange={(event) =>
                            setVariables((prev) =>
                              prev.map((item, i) =>
                                i === index
                                  ? { ...item, required: event.target.checked }
                                  : item,
                              ),
                            )
                          }
                        />
                        <span>{t("Required")}</span>
                      </label>
                      <button
                        type="button"
                        className="icon-button"
                        aria-label={t("Remove variable")}
                        onClick={() =>
                          setVariables((prev) =>
                            prev.filter((_, i) => i !== index),
                          )
                        }
                      >
                        <Trash2 size={14} aria-hidden="true" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          {executionMode === "fanout" && (
            <section className="surface-card surface-card--compact surface-card--flat gap-2.5 p-3">
              <div className="workflow-editor__section-head flex items-center justify-between">
                <h3 className="m-0 text-base text-ink">{t("Shot prompts")}</h3>
                <button
                  type="button"
                  className="button button--secondary button--small"
                  onClick={() =>
                    setShots((prev) => [
                      ...prev,
                      {
                        id: `shot-${prev.length + 1}`,
                        label: `Shot ${prev.length + 1}`,
                        prompt: "",
                        enabled: true,
                      },
                    ])
                  }
                >
                  <Plus size={14} aria-hidden="true" />
                  <span>{t("Add shot")}</span>
                </button>
              </div>
              <div className="surface-stack gap-2.5">
                {shots.map((shot, index) => (
                  <div className="surface-card surface-card--compact gap-2 p-2.5" key={`${shot.id}-${index}`}>
                    <div className="surface-row workflow-editor__shot-head">
                      <input
                        className="field-control field-control--compact flex-1"
                        type="text"
                        value={shot.label}
                        aria-label={t("Shot label")}
                        onChange={(event) =>
                          setShots((prev) =>
                            prev.map((item, i) =>
                              i === index ? { ...item, label: event.target.value } : item,
                            ),
                          )
                        }
                      />
                      <ShotAspectSelect
                        shot={shot}
                        onChange={(next) =>
                          setShots((prev) => prev.map((item, i) => (i === index ? next : item)))
                        }
                      />
                      {shots.length > 1 && (
                        <button
                          type="button"
                          className="icon-button"
                          aria-label={t("Remove shot")}
                          onClick={() =>
                            setShots((prev) => prev.filter((_, i) => i !== index))
                          }
                        >
                          <Trash2 size={14} aria-hidden="true" />
                        </button>
                      )}
                    </div>
                    <textarea
                      className="field-control"
                      rows={2}
                      value={shot.prompt}
                      placeholder={t(
                        "Prompt using {{slot_key}} placeholders, e.g. Portrait of {{subject}}...",
                      )}
                      onChange={(event) =>
                        setShots((prev) =>
                          prev.map((item, i) =>
                            i === index ? { ...item, prompt: event.target.value } : item,
                          ),
                        )
                      }
                    />
                  </div>
                ))}
              </div>
            </section>
          )}
    </>
  );
}
