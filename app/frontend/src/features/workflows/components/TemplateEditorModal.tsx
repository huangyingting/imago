import { Plus, Trash2, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { useDialogFocus, useScrollLock } from "../../../hooks/useOverlay";
import { isMessageKey, serviceLabel, useI18n } from "../../../i18n";
import type {
  ModelBackend,
  NumericRange,
  WorkflowExecutionMode,
  WorkflowSeedStrategy,
  WorkflowTemplate,
  WorkflowTemplateCategory,
  WorkflowTemplateDraft,
  WorkflowTemplateI18n,
  WorkflowTemplateVariableOption,
  WorkflowVariableKind,
} from "../../../types/api";
import {
  availableReferenceModes,
  SHOT_ASPECT_PRESETS,
  shotAspectPresetId,
} from "../domain";

interface SlotDraft {
  key: string;
  label: string;
  role: string;
  overflow_role: string;
  required: boolean;
  multiple: boolean;
  max_items: number;
  mask: boolean;
  fallback_text: string;
  description: string;
  i18n?: WorkflowTemplateI18n;
}

interface VariableDraft {
  key: string;
  label: string;
  kind: WorkflowVariableKind;
  default: string;
  optionsText: string;
  originalOptions?: WorkflowTemplateVariableOption[];
  placeholder: string;
  description: string;
  required: boolean;
  i18n?: WorkflowTemplateI18n;
}

interface ShotDraft {
  id: string;
  label: string;
  prompt: string;
  width?: number;
  height?: number;
  use_source_size?: boolean;
  enabled: boolean;
  i18n?: WorkflowTemplateI18n;
}

interface TemplateEditorModalProps {
  open: boolean;
  mode: "create" | "edit" | "duplicate" | "import";
  initialTemplate: WorkflowTemplate | null;
  initialDraft?: WorkflowTemplateDraft | null;
  modelBackends: Record<string, ModelBackend>;
  /** The most images one slot may take, as the service publishes it. */
  maxSlotItems: number;
  /** Bounds of a requested output side; null until the service lists them. */
  outputSide: Required<NumericRange> | null;
  /** Template categories in display order, as the service publishes them. */
  categories: Array<{ id: WorkflowTemplateCategory; label: string }>;
  saving: boolean;
  error: string | null;
  onClose: () => void;
  onSave: (draft: WorkflowTemplateDraft, editingId: string | null) => void;
}

function serializeOptionsText(options?: WorkflowTemplateVariableOption[]): string {
  if (!options?.length) return "";
  return options
    .map((opt) =>
      opt.label && opt.label !== opt.value
        ? `${opt.label} | ${opt.value}`
        : opt.value,
    )
    .join("\n");
}

function parseOptionsText(
  raw: string,
  originalOptions?: WorkflowTemplateVariableOption[],
): WorkflowTemplateVariableOption[] {
  const byValue = new Map(
    (originalOptions ?? []).map((opt) => [opt.value, opt]),
  );
  const seen = new Set<string>();
  const result: WorkflowTemplateVariableOption[] = [];
  for (const rawLine of raw.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const sep = line.indexOf("|");
    let label: string;
    let value: string;
    if (sep !== -1) {
      label = line.slice(0, sep).trim();
      value = line.slice(sep + 1).trim();
      if (!value) continue;
      if (!label) label = value;
    } else {
      label = line;
      value = line;
    }
    if (seen.has(value)) continue;
    seen.add(value);
    const preserved = byValue.get(value);
    result.push({
      value,
      label,
      ...(preserved?.i18n ? { i18n: preserved.i18n } : {}),
    });
  }
  return result;
}

function parseTagList(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(",")) {
    const tag = part
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9_-]/g, "_");
    if (!tag || seen.has(tag)) continue;
    seen.add(tag);
    out.push(tag);
  }
  return out;
}

function defaultSlotsForMode(
  executionMode: WorkflowExecutionMode,
  roles: Array<{ role: string; min: number; max: number; mask: boolean }>,
  maxSlotItems: number,
): SlotDraft[] {
  const primaryRole = roles.find((r) => !r.mask)?.role ?? "source";
  const secondaryRole = roles.find((r) => !r.mask && r.role !== primaryRole)?.role ?? "";
  if (executionMode === "per_image") {
    return [
      {
        key: "photos",
        label: "Photos to process",
        role: primaryRole,
        overflow_role: "",
        required: true,
        multiple: true,
        max_items: maxSlotItems,
        mask: false,
        fallback_text: "the photo",
        description: "Upload one or more photos; each photo runs as a separate job.",
      },
    ];
  }
  if (executionMode === "prompt_file") {
    return [
      {
        key: "refs",
        label: "Reference images",
        role: primaryRole,
        overflow_role: secondaryRole,
        required: true,
        multiple: true,
        // As many images as the mode's image roles take together.
        max_items: Math.max(1, Math.min(
          maxSlotItems,
          roles.filter((role) => !role.mask).reduce((total, role) => total + role.max, 0),
        )),
        mask: false,
        fallback_text: "the reference image",
        description: "Upload shared reference photos and cite them as {{ref1}}, {{ref2}}, etc.",
      },
    ];
  }
  return [
    {
      key: "subject",
      label: "Subject portrait",
      role: primaryRole,
      overflow_role: "",
      required: true,
      multiple: false,
      max_items: 1,
      mask: false,
      fallback_text: "the person",
      description: "Primary reference image reused across every shot.",
    },
  ];
}

export function TemplateEditorModal({
  open,
  mode,
  initialTemplate,
  initialDraft = null,
  modelBackends,
  maxSlotItems,
  outputSide,
  categories,
  saving,
  error,
  onClose,
  onSave,
}: TemplateEditorModalProps) {
  const { locale, t } = useI18n();
  const discoveredModes = useMemo(
    () => availableReferenceModes(modelBackends),
    [modelBackends],
  );

  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [category, setCategory] = useState<WorkflowTemplateCategory>("custom");
  const [executionMode, setExecutionMode] =
    useState<WorkflowExecutionMode>("fanout");
  const [referenceMode, setReferenceMode] = useState<string>(
    discoveredModes[0]?.id ?? "",
  );
  const [producesText, setProducesText] = useState("");
  const [acceptsText, setAcceptsText] = useState("");
  const [preservedI18n, setPreservedI18n] = useState<
    WorkflowTemplateI18n | undefined
  >(undefined);
  const [slots, setSlots] = useState<SlotDraft[]>([]);
  const [variables, setVariables] = useState<VariableDraft[]>([]);
  const [shots, setShots] = useState<ShotDraft[]>([]);
  const [defaultPrompt, setDefaultPrompt] = useState("");
  const [useSourceSize, setUseSourceSize] = useState(false);
  const [width, setWidth] = useState("1024");
  const [height, setHeight] = useState("1536");
  const [referenceVariant, setReferenceVariant] = useState("");
  const [referenceStrength, setReferenceStrength] = useState("");
  const [seedStrategy, setSeedStrategy] =
    useState<WorkflowSeedStrategy>("incremental");
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setLocalError(null);
    const seedSource = initialTemplate ?? initialDraft;
    if (seedSource) {
      setName(
        mode === "duplicate"
          ? `${seedSource.name} (Custom)`
          : seedSource.name,
      );
      setDescription(seedSource.description ?? "");
      setCategory(
        mode === "duplicate" ? "custom" : seedSource.category,
      );
      setExecutionMode(seedSource.execution_mode);
      setReferenceMode(
        seedSource.required_reference_mode ??
          discoveredModes[0]?.id ??
          "",
      );
      setProducesText((seedSource.produces ?? []).join(", "));
      setAcceptsText((seedSource.accepts ?? []).join(", "));
      setPreservedI18n(mode === "duplicate" ? undefined : seedSource.i18n);
      setSlots(
        seedSource.slots.map((slot) => ({
          key: slot.key,
          label: slot.label,
          role: slot.role,
          overflow_role: slot.overflow_role ?? "",
          required: Boolean(slot.required ?? true),
          multiple: Boolean(slot.multiple),
          max_items: slot.max_items ?? (slot.multiple ? 24 : 1),
          mask: Boolean(slot.mask),
          fallback_text: slot.fallback_text ?? "",
          description: slot.description ?? "",
          ...(slot.i18n ? { i18n: slot.i18n } : {}),
        })),
      );
      setVariables(
        (seedSource.variables ?? []).map((variable) => ({
          key: variable.key,
          label: variable.label,
          kind: variable.kind ?? "text",
          default: variable.default ?? "",
          optionsText: serializeOptionsText(variable.options),
          originalOptions: variable.options,
          placeholder: variable.placeholder ?? "",
          description: variable.description ?? "",
          required: Boolean(variable.required),
          ...(variable.i18n ? { i18n: variable.i18n } : {}),
        })),
      );
      setShots(
        (seedSource.shots ?? []).map((shot, idx) => ({
          id: shot.id ?? `shot-${idx + 1}`,
          label: shot.label,
          prompt: shot.prompt,
          ...(shot.width ? { width: shot.width } : {}),
          ...(shot.height ? { height: shot.height } : {}),
          ...(shot.use_source_size ? { use_source_size: true } : {}),
          enabled: shot.enabled ?? true,
          ...(shot.i18n ? { i18n: shot.i18n } : {}),
        })),
      );
      setDefaultPrompt(seedSource.default_prompt ?? "");
      const defaults = seedSource.defaults ?? {};
      setUseSourceSize(Boolean(defaults.use_source_size));
      setWidth(String(defaults.width ?? 1024));
      setHeight(String(defaults.height ?? 1536));
      setReferenceVariant(defaults.reference_variant ?? "");
      setReferenceStrength(
        defaults.reference_strength != null
          ? String(defaults.reference_strength)
          : "",
      );
      setSeedStrategy(defaults.seed_strategy ?? "incremental");
    } else {
      const initialRefMode = discoveredModes[0];
      setName("");
      setDescription("");
      setCategory("custom");
      setExecutionMode("fanout");
      setReferenceMode(initialRefMode?.id ?? "");
      setProducesText("");
      setAcceptsText("any");
      setPreservedI18n(undefined);
      setSlots(
        defaultSlotsForMode(
          "fanout",
          initialRefMode?.roles ?? [],
          maxSlotItems,
        ),
      );
      setVariables([]);
      setShots([
        {
          id: "shot-1",
          label: "Shot 1",
          prompt:
            "Editorial portrait of the person in {{subject}}, soft natural window light, shallow depth of field.",
          enabled: true,
        },
      ]);
      setDefaultPrompt("");
      setUseSourceSize(false);
      setWidth("1024");
      setHeight("1536");
      setReferenceVariant("");
      setReferenceStrength("");
      setSeedStrategy("incremental");
    }
  }, [open, initialTemplate, initialDraft, mode, discoveredModes, maxSlotItems]);

  // Escape closes only the top-most dialog; focus stays inside it.
  const dialogRef = useRef<HTMLDivElement>(null);
  useScrollLock(open);
  useDialogFocus(open, () => {
    if (!saving) onClose();
  }, dialogRef);

  if (!open) {
    return null;
  }

  const activeModeSpec = discoveredModes.find((m) => m.id === referenceMode);
  const roleChoices = activeModeSpec?.roles.map((r) => r.role) ?? [
    "source",
    "reference",
  ];

  const handleModeChange = (nextExec: WorkflowExecutionMode) => {
    setExecutionMode(nextExec);
    if (mode === "create") {
      setSlots(
        defaultSlotsForMode(
          nextExec,
          activeModeSpec?.roles ?? [],
          maxSlotItems,
        ),
      );
      if (nextExec === "fanout" && shots.length === 0) {
        setShots([
          {
            id: "shot-1",
            label: "Shot 1",
            prompt:
              "Editorial portrait of the person in {{subject}}, natural light.",
            enabled: true,
          },
        ]);
      }
    }
  };

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    setLocalError(null);
    const trimmedName = name.trim();
    if (!trimmedName) {
      setLocalError(t("Template name is required."));
      return;
    }
    if (slots.length === 0) {
      setLocalError(t("Add at least one photo slot."));
      return;
    }
    const cleanSlots = slots.map((slot, index) => {
      const normalizedKey = slot.key
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9_]/g, "_");
      return {
        key: /^[a-z]/.test(normalizedKey)
          ? normalizedKey
          : `slot_${index + 1}`,
        label: slot.label.trim() || `Slot ${index + 1}`,
        role: slot.role.trim() || roleChoices[0] || "source",
        ...(slot.overflow_role.trim()
          ? { overflow_role: slot.overflow_role.trim() }
          : {}),
        required: slot.required,
        multiple: slot.multiple,
        max_items: slot.multiple ? Math.max(1, Number(slot.max_items) || 1) : 1,
        mask: slot.mask,
        fallback_text: slot.fallback_text.trim(),
        description: slot.description.trim(),
        ...(slot.i18n ? { i18n: slot.i18n } : {}),
      };
    });

    const cleanVariables = variables.map((variable, index) => {
      const normalizedKey = variable.key
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9_]/g, "_");
      const options =
        variable.kind === "select"
          ? parseOptionsText(variable.optionsText, variable.originalOptions)
          : [];
      const cleanDefault = variable.default.trim();
      if (variable.kind === "select" && options.length === 0 && cleanDefault) {
        options.push({ value: cleanDefault, label: cleanDefault });
      }
      const optionValues = new Set(options.map((opt) => opt.value));
      return {
        key: /^[a-z]/.test(normalizedKey)
          ? normalizedKey
          : `var_${index + 1}`,
        label: variable.label.trim() || `Variable ${index + 1}`,
        kind: variable.kind,
        default:
          variable.kind === "select"
            ? cleanDefault && optionValues.has(cleanDefault)
              ? cleanDefault
              : options[0]?.value ?? ""
            : cleanDefault,
        ...(variable.kind === "select" ? { options } : {}),
        placeholder: variable.placeholder.trim(),
        description: variable.description.trim(),
        required: variable.required,
        ...(variable.i18n ? { i18n: variable.i18n } : {}),
      };
    });
    const invalidSelect = cleanVariables.find(
      (v) => v.kind === "select" && (!v.options || v.options.length === 0),
    );
    if (invalidSelect) {
      setLocalError(
        t('Select variable "{label}" needs at least one option.', {
          label: invalidSelect.label,
        }),
      );
      return;
    }

    const parsedWidth = Number.parseInt(width, 10);
    const parsedHeight = Number.parseInt(height, 10);
    const parsedStrength =
      referenceStrength.trim() !== ""
        ? Number.parseFloat(referenceStrength.trim())
        : null;
    const produces = parseTagList(producesText);
    const accepts = parseTagList(acceptsText);
    const draft: WorkflowTemplateDraft = {
      name: trimmedName,
      description: description.trim(),
      category,
      execution_mode: executionMode,
      required_reference_mode: referenceMode || null,
      ...(produces.length > 0 ? { produces } : {}),
      ...(accepts.length > 0 ? { accepts } : {}),
      ...(preservedI18n ? { i18n: preservedI18n } : {}),
      slots: cleanSlots,
      ...(cleanVariables.length > 0 ? { variables: cleanVariables } : {}),
      ...(executionMode === "fanout"
        ? {
            shots: shots
              .filter((shot) => shot.prompt.trim())
              .map((shot, idx) => ({
                id: shot.id.trim() || `shot-${idx + 1}`,
                label: shot.label.trim() || `Shot ${idx + 1}`,
                prompt: shot.prompt.trim(),
                ...(shot.use_source_size ? { use_source_size: true } : {}),
                ...(!shot.use_source_size && shot.width && shot.height
                  ? { width: shot.width, height: shot.height }
                  : {}),
                enabled: shot.enabled,
                ...(shot.i18n ? { i18n: shot.i18n } : {}),
              })),
          }
        : {}),
      ...(executionMode === "per_image"
        ? { default_prompt: defaultPrompt.trim() }
        : {}),
      defaults: {
        use_source_size: useSourceSize,
        ...(!useSourceSize &&
        Number.isFinite(parsedWidth) &&
        parsedWidth >= (outputSide?.min ?? 1)
          ? { width: parsedWidth }
          : {}),
        ...(!useSourceSize &&
        Number.isFinite(parsedHeight) &&
        parsedHeight >= (outputSide?.min ?? 1)
          ? { height: parsedHeight }
          : {}),
        ...(referenceVariant.trim()
          ? { reference_variant: referenceVariant.trim() }
          : {}),
        ...(parsedStrength !== null && Number.isFinite(parsedStrength)
          ? { reference_strength: parsedStrength }
          : {}),
        seed_strategy: seedStrategy,
      },
    };
    if (executionMode === "fanout" && (!draft.shots || draft.shots.length === 0)) {
      setLocalError(t("Add at least one shot prompt."));
      return;
    }
    onSave(draft, mode === "edit" ? (initialTemplate?.id ?? null) : null);
  };

  const title =
    mode === "edit"
      ? t("Edit custom template")
      : mode === "duplicate"
        ? t("Duplicate template")
        : mode === "import"
          ? t("Import workflow template")
          : t("New workflow template");

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget && !saving) onClose();
      }}
    >
      <div
        className="modal workflow-editor-modal"
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="workflow-editor-title"
      >
        <header className="workflow-editor-modal__head">
          <div>
            <h2 id="workflow-editor-title">{title}</h2>
            <p className="workflow-editor-modal__sub">
              {t(
                "Define photo slots and reusable shot prompts. Use {{slot_key}} or {{ref1}} to reference uploaded photos.",
              )}
            </p>
          </div>
          <button
            type="button"
            className="icon-button"
            aria-label={t("Close")}
            onClick={onClose}
            disabled={saving}
          >
            <X size={16} aria-hidden="true" />
          </button>
        </header>

        <form className="workflow-editor-modal__body" onSubmit={handleSubmit}>
          {(localError || error) && (
            <p className="workflow-inline-error" role="alert">
              {localError || error}
            </p>
          )}

          <div className="workflow-editor__grid">
            <label className="workflow-field">
              <span>{t("Template name")}</span>
              <input
                type="text"
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder={t("e.g. Studio Wedding Set")}
                required
              />
            </label>

            <label className="workflow-field">
              <span>{t("Category")}</span>
              <select
                value={category}
                onChange={(event) =>
                  setCategory(event.target.value as WorkflowTemplateCategory)
                }
              >
                {categories.map((cat) => (
                  <option key={cat.id} value={cat.id}>
                    {serviceLabel(cat.label, locale, t)}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <label className="workflow-field">
            <span>{t("Description")}</span>
            <input
              type="text"
              value={description}
              onChange={(event) => setDescription(event.target.value)}
              placeholder={t("Short guidance shown on the template card")}
            />
          </label>

          <div className="workflow-editor__grid">
            <label className="workflow-field">
              <span>{t("Execution mode")}</span>
              <select
                value={executionMode}
                onChange={(event) =>
                  handleModeChange(event.target.value as WorkflowExecutionMode)
                }
              >
                <option value="fanout">{t("Shot list (1 input set → N shots)")}</option>
                <option value="per_image">{t("Per photo (N photos → N jobs)")}</option>
                <option value="prompt_file">{t("Prompt file + shared references")}</option>
              </select>
            </label>

            <label className="workflow-field">
              <span>{t("Reference mode")}</span>
              <select
                value={referenceMode}
                onChange={(event) => setReferenceMode(event.target.value)}
              >
                {discoveredModes.length > 0 ? (
                  discoveredModes.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.label} ({item.id})
                    </option>
                  ))
                ) : (
                  <option value={referenceMode}>{referenceMode}</option>
                )}
              </select>
            </label>
          </div>

          <section className="workflow-editor__section">
            <div className="workflow-editor__section-head">
              <h3>{t("Photo slots")}</h3>
              <button
                type="button"
                className="button button--ghost button--sm"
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

            <div className="workflow-editor__list">
              {slots.map((slot, index) => (
                <div className="workflow-editor__row" key={`${slot.key}-${index}`}>
                  <div className="workflow-editor__slot-fields">
                    <label className="workflow-field">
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
                    <label className="workflow-field">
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
                    <label className="workflow-field">
                      <span>{t("Role")}</span>
                      <select
                        value={slot.role}
                        onChange={(event) =>
                          setSlots((prev) =>
                            prev.map((item, i) =>
                              i === index ? { ...item, role: event.target.value } : item,
                            ),
                          )
                        }
                      >
                        {roleChoices.map((role) => (
                          <option key={role} value={role}>
                            {role}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                  <div className="workflow-editor__slot-flags">
                    <label className="workflow-check">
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
                    <label className="workflow-check">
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
                      <label className="workflow-inline-num">
                        <span>{t("Max")}</span>
                        <input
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

          <section className="workflow-editor__section">
            <div className="workflow-editor__section-head">
              <h3>{t("Template variables")}</h3>
              <button
                type="button"
                className="button button--ghost button--sm"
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
              <div className="workflow-editor__list">
                {variables.map((variable, index) => (
                  <div
                    className="workflow-editor__row"
                    key={`${variable.key}-${index}`}
                  >
                    <div className="workflow-editor__slot-fields">
                      <label className="workflow-field">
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
                      <label className="workflow-field">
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
                      <label className="workflow-field">
                        <span>{t("Input type")}</span>
                        <select
                          value={variable.kind}
                          onChange={(event) =>
                            setVariables((prev) =>
                              prev.map((item, i) =>
                                i === index
                                  ? {
                                      ...item,
                                      kind: event.target
                                        .value as WorkflowVariableKind,
                                    }
                                  : item,
                              ),
                            )
                          }
                        >
                          <option value="text">{t("Text")}</option>
                          <option value="select">{t("Choice list")}</option>
                        </select>
                      </label>
                    </div>
                    <div className="workflow-editor__grid">
                      <label className="workflow-field">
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
                        <label className="workflow-field">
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
                        <label className="workflow-field">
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
                    <div className="workflow-editor__slot-flags">
                      <label className="workflow-check">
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
            <section className="workflow-editor__section">
              <div className="workflow-editor__section-head">
                <h3>{t("Shot prompts")}</h3>
                <button
                  type="button"
                  className="button button--ghost button--sm"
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
              <div className="workflow-editor__list">
                {shots.map((shot, index) => (
                  <div className="workflow-editor__row" key={`${shot.id}-${index}`}>
                    <div className="workflow-editor__shot-head">
                      <input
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
                      <select
                        className="workflow-shot-aspect"
                        aria-label={t("Shot aspect ratio")}
                        value={shotAspectPresetId(shot)}
                        onChange={(event) => {
                          const preset = SHOT_ASPECT_PRESETS.find(
                            (p) => p.id === event.target.value,
                          );
                          if (!preset) return;
                          setShots((prev) =>
                            prev.map((item, i) =>
                              i === index
                                ? {
                                    ...item,
                                    width: preset.width,
                                    height: preset.height,
                                    use_source_size: Boolean(
                                      preset.use_source_size,
                                    ),
                                  }
                                : item,
                            ),
                          );
                        }}
                      >
                        {SHOT_ASPECT_PRESETS.map((preset) => (
                          <option key={preset.id} value={preset.id}>
                            {isMessageKey(preset.label)
                              ? t(preset.label)
                              : preset.label}
                          </option>
                        ))}
                      </select>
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

          {executionMode === "per_image" && (
            <label className="workflow-field">
              <span>{t("Default prompt for each photo")}</span>
              <textarea
                rows={3}
                value={defaultPrompt}
                onChange={(event) => setDefaultPrompt(event.target.value)}
                placeholder={t(
                  "Describe the edit to apply to every uploaded photo using {{source}}...",
                )}
              />
            </label>
          )}

          <div className="workflow-editor__grid workflow-editor__grid--3">
            <label className="workflow-check">
              <input
                type="checkbox"
                checked={useSourceSize}
                onChange={(event) => setUseSourceSize(event.target.checked)}
              />
              <span>{t("Match source photo size")}</span>
            </label>
            {!useSourceSize && (
              <>
                <label className="workflow-field">
                  <span>{t("Default width")}</span>
                  <input
                    type="number"
                    min={outputSide?.min}
                    max={outputSide?.max}
                    step={16}
                    value={width}
                    onChange={(event) => setWidth(event.target.value)}
                  />
                </label>
                <label className="workflow-field">
                  <span>{t("Default height")}</span>
                  <input
                    type="number"
                    min={outputSide?.min}
                    max={outputSide?.max}
                    step={16}
                    value={height}
                    onChange={(event) => setHeight(event.target.value)}
                  />
                </label>
              </>
            )}
          </div>

          {activeModeSpec &&
            ((activeModeSpec.variants?.length ?? 0) > 0 ||
              activeModeSpec.strength != null) && (
              <div className="workflow-editor__grid">
                {(activeModeSpec.variants?.length ?? 0) > 0 && (
                  <label className="workflow-field">
                    <span>{t("Default reference variant")}</span>
                    <select
                      value={referenceVariant}
                      onChange={(event) =>
                        setReferenceVariant(event.target.value)
                      }
                    >
                      <option value="">{t("Model default")}</option>
                      {activeModeSpec.variants.map((variant) => (
                        <option key={variant} value={variant}>
                          {activeModeSpec.variant_text?.[variant]?.label ??
                            variant}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {activeModeSpec.strength != null && (
                  <label className="workflow-field">
                    <span>{t("Default reference strength")}</span>
                    <input
                      type="number"
                      min={activeModeSpec.strength[0]}
                      max={activeModeSpec.strength[1]}
                      step={0.05}
                      value={referenceStrength}
                      placeholder="1.0"
                      onChange={(event) =>
                        setReferenceStrength(event.target.value)
                      }
                    />
                  </label>
                )}
              </div>
            )}

          <div className="workflow-editor__grid">
            <label className="workflow-field">
              <span>{t("Produces tags (for chaining)")}</span>
              <input
                type="text"
                value={producesText}
                placeholder={t("e.g. portrait, scene")}
                onChange={(event) => setProducesText(event.target.value)}
              />
            </label>
            <label className="workflow-field">
              <span>{t("Accepts tags (for chaining)")}</span>
              <input
                type="text"
                value={acceptsText}
                placeholder={t("e.g. cutout, portrait, any")}
                onChange={(event) => setAcceptsText(event.target.value)}
              />
            </label>
          </div>

          <label className="workflow-field">
            <span>{t("Default seed strategy")}</span>
            <select
              value={seedStrategy}
              onChange={(event) =>
                setSeedStrategy(event.target.value as WorkflowSeedStrategy)
              }
            >
              <option value="incremental">{t("Incremental (base + index)")}</option>
              <option value="random">{t("Random per shot")}</option>
              <option value="fixed">{t("Fixed seed across shots")}</option>
            </select>
          </label>

          <footer className="workflow-editor-modal__foot">
            <button
              type="button"
              className="button button--ghost"
              onClick={onClose}
              disabled={saving}
            >
              {t("Cancel")}
            </button>
            <button
              type="submit"
              className="button button--primary"
              disabled={saving}
            >
              {saving ? t("Saving…") : t("Save template")}
            </button>
          </footer>
        </form>
      </div>
    </div>
  );
}
