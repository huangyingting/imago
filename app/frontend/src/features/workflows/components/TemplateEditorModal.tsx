import { useEffect, useMemo, useState } from "react";

import { Modal } from "../../../components/ui/Modal";
import { Select } from "../../../components/ui/Select";
import { Button, Field, Notice, Switch } from "../../../components/ui";
import { serviceLabel, useI18n } from "../../../i18n";
import type {
  ModelBackend,
  NumericRange,
  WorkflowExecutionMode,
  WorkflowSeedStrategy,
  WorkflowTemplate,
  WorkflowTemplateCategory,
  WorkflowTemplateDefaults,
  WorkflowTemplateDraft,
  WorkflowTemplateI18n,
} from "../../../types/api";
import {
  availableReferenceModes,
} from "../domain";
import {
  EDITED_DEFAULTS,
  type ShotDraft,
  type SlotDraft,
  type VariableDraft,
  defaultSlotsForMode,
  parseOptionsText,
  parseTagList,
  serializeOptionsText,
} from "./templateEditorDraft";
import { TemplateEditorSections } from "./TemplateEditorSections";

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
  // The defaults the editor does not expose, kept as the template had them.
  const [preservedDefaults, setPreservedDefaults] = useState<WorkflowTemplateDefaults>({});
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
      setPreservedDefaults(
        Object.fromEntries(
          Object.entries(defaults).filter(([key]) => !EDITED_DEFAULTS.has(key)),
        ) as WorkflowTemplateDefaults,
      );
      setUseSourceSize(Boolean(defaults.use_source_size));
      // A template without a size renders at the model's; leave it unset.
      setWidth(defaults.width != null ? String(defaults.width) : "");
      setHeight(defaults.height != null ? String(defaults.height) : "");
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
      setPreservedDefaults({});
      setPreservedI18n(undefined);
      setSlots(
        defaultSlotsForMode(
          "fanout",
          initialRefMode?.roles ?? [],
          maxSlotItems,
          t,
        ),
      );
      setVariables([]);
      setShots([
        {
          id: "shot-1",
          label: t("Shot 1"),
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
  }, [open, initialTemplate, initialDraft, mode, discoveredModes, maxSlotItems, t]);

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
          t,
        ),
      );
      if (nextExec === "fanout" && shots.length === 0) {
        setShots([
          {
            id: "shot-1",
            label: t("Shot 1"),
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
        ...preservedDefaults,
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
    <Modal
      title={title}
      description={t(
        "Define photo slots and reusable shot prompts. Use {{slot_key}} or {{ref1}} to reference uploaded photos.",
      )}
      onClose={onClose}
      closeLabel={t("Close")}
      closeDisabled={saving}
      size="lg"
      className="workflow-editor-modal"
    >

        <form className="py-4 px-5 overflow-y-auto flex flex-col gap-3.5" onSubmit={handleSubmit}>
          {(localError || error) && (
            <Notice tone="danger" compact role="alert">
              {localError || error}
            </Notice>
          )}

          <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
            <Field id="tpl-editor-name" label={t("Template name")}>
              <input
                id="tpl-editor-name"
                type="text"
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder={t("e.g. Studio Wedding Set")}
                required
              />
            </Field>

            <Field id="tpl-editor-category" label={t("Category")}>
              <Select
                id="tpl-editor-category"
                compact
                ariaLabel={t("Category")}
                value={category}
                options={categories.map((cat) => ({
                  value: cat.id,
                  label: serviceLabel(cat.label, locale, t),
                }))}
                onChange={(next) => setCategory(next as WorkflowTemplateCategory)}
              />
            </Field>
          </div>

          <Field id="tpl-editor-desc" label={t("Description")}>
            <input
              id="tpl-editor-desc"
              type="text"
              value={description}
              onChange={(event) => setDescription(event.target.value)}
              placeholder={t("Short guidance shown on the template card")}
            />
          </Field>

          <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
            <Field id="tpl-editor-exec-mode" label={t("Execution mode")}>
              <Select
                id="tpl-editor-exec-mode"
                compact
                ariaLabel={t("Execution mode")}
                value={executionMode}
                options={[
                  {
                    value: "fanout",
                    label: t("Shot list (1 input set → N shots)"),
                  },
                  {
                    value: "per_image",
                    label: t("Per photo (N photos → N jobs)"),
                  },
                  {
                    value: "prompt_file",
                    label: t("Prompt file + shared references"),
                  },
                ]}
                onChange={(next) =>
                  handleModeChange(next as WorkflowExecutionMode)
                }
              />
            </Field>

            <Field id="tpl-editor-ref-mode" label={t("Reference mode")}>
              <Select
                id="tpl-editor-ref-mode"
                compact
                ariaLabel={t("Reference mode")}
                value={referenceMode}
                options={
                  discoveredModes.length > 0
                    ? discoveredModes.map((item) => ({
                        value: item.id,
                        label: `${item.label} (${item.id})`,
                      }))
                    : [{ value: referenceMode, label: referenceMode }]
                }
                onChange={setReferenceMode}
              />
            </Field>
          </div>

          <TemplateEditorSections
            executionMode={executionMode}
            slots={slots}
            setSlots={setSlots}
            variables={variables}
            setVariables={setVariables}
            shots={shots}
            setShots={setShots}
            roleChoices={roleChoices}
            maxSlotItems={maxSlotItems}
          />

          {executionMode === "per_image" && (
            <Field
              id="tpl-editor-default-prompt"
              label={t("Default prompt for each photo")}
            >
              <textarea
                id="tpl-editor-default-prompt"
                rows={3}
                value={defaultPrompt}
                onChange={(event) => setDefaultPrompt(event.target.value)}
                placeholder={t(
                  "Describe the edit to apply to every uploaded photo using {{source}}...",
                )}
              />
            </Field>
          )}

          <div className="grid grid-cols-3 max-desktop:grid-cols-1 gap-2.5 items-end">
            <Switch
              checked={useSourceSize}
              onChange={setUseSourceSize}
              label={t("Match source photo size")}
            />
            {!useSourceSize && (
              <>
                <Field id="tpl-editor-width" label={t("Default width")}>
                  <input
                    id="tpl-editor-width"
                    type="number"
                    min={outputSide?.min}
                    max={outputSide?.max}
                    step={16}
                    value={width}
                    onChange={(event) => setWidth(event.target.value)}
                  />
                </Field>
                <Field id="tpl-editor-height" label={t("Default height")}>
                  <input
                    id="tpl-editor-height"
                    type="number"
                    min={outputSide?.min}
                    max={outputSide?.max}
                    step={16}
                    value={height}
                    onChange={(event) => setHeight(event.target.value)}
                  />
                </Field>
              </>
            )}
          </div>

          {activeModeSpec &&
            ((activeModeSpec.variants?.length ?? 0) > 0 ||
              activeModeSpec.strength != null) && (
              <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
                {(activeModeSpec.variants?.length ?? 0) > 0 && (
                  <Field
                    id="tpl-editor-ref-variant"
                    label={t("Default reference variant")}
                  >
                    <Select
                      id="tpl-editor-ref-variant"
                      compact
                      ariaLabel={t("Default reference variant")}
                      value={referenceVariant}
                      options={[
                        { value: "", label: t("Model default") },
                        ...activeModeSpec.variants.map((variant) => ({
                          value: variant,
                          label:
                            activeModeSpec.variant_text?.[variant]?.label ??
                            variant,
                        })),
                      ]}
                      onChange={setReferenceVariant}
                    />
                  </Field>
                )}
                {activeModeSpec.strength != null && (
                  <Field
                    id="tpl-editor-ref-strength"
                    label={t("Default reference strength")}
                  >
                    <input
                      id="tpl-editor-ref-strength"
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
                  </Field>
                )}
              </div>
            )}

          <div className="grid grid-cols-2 max-desktop:grid-cols-1 gap-2.5">
            <Field
              id="tpl-editor-produces"
              label={t("Produces tags (for chaining)")}
            >
              <input
                id="tpl-editor-produces"
                type="text"
                value={producesText}
                placeholder={t("e.g. portrait, scene")}
                onChange={(event) => setProducesText(event.target.value)}
              />
            </Field>
            <Field
              id="tpl-editor-accepts"
              label={t("Accepts tags (for chaining)")}
            >
              <input
                id="tpl-editor-accepts"
                type="text"
                value={acceptsText}
                placeholder={t("e.g. cutout, portrait, any")}
                onChange={(event) => setAcceptsText(event.target.value)}
              />
            </Field>
          </div>

          <Field
            id="tpl-editor-seed-strategy"
            label={t("Default seed strategy")}
          >
            <Select
              id="tpl-editor-seed-strategy"
              compact
              ariaLabel={t("Default seed strategy")}
              value={seedStrategy}
              options={[
                { value: "incremental", label: t("Incremental (base + index)") },
                { value: "random", label: t("Random per shot") },
                { value: "fixed", label: t("Fixed seed across shots") },
              ]}
              onChange={(next) => setSeedStrategy(next as WorkflowSeedStrategy)}
            />
          </Field>

          <footer className="modal__footer modal__footer--divided">
            <Button
              variant="secondary"
              onClick={onClose}
              disabled={saving}
            >
              {t("Cancel")}
            </Button>
            <Button
              type="submit"
              variant="primary"
              disabled={saving}
            >
              {saving ? t("Saving…") : t("Save template")}
            </Button>
          </footer>
        </form>
    </Modal>
  );
}
