import { Check, Pencil, SlidersHorizontal, X } from "lucide-react";
import type { RefObject } from "react";

import type { SelectOption } from "../../../components/Select";
import { serviceLabel, useI18n } from "../../../i18n";
import type {
  EditSession,
  ModelBackend,
  ReferenceMode,
} from "../../../types/api";
import { Field, IconButton, PopoverMenu, Select, Switch } from "../../../ui";
import { modelDisplayName } from "../../../lib/images";

export interface EditChatHeaderProps {
  session: EditSession;
  settingsWrapRef: RefObject<HTMLDivElement | null>;
  renameInputRef: RefObject<HTMLInputElement | null>;
  renamingSession: boolean;
  renameDraft: string;
  renamingBusy: boolean;
  onRenameDraftChange: (value: string) => void;
  onStartRename: () => void;
  onCancelRename: () => void;
  onCommitRename: () => void;
  showSettings: boolean;
  onToggleSettings: () => void;
  editCapableModels: string[];
  modelBackends: Record<string, ModelBackend>;
  activeBackend: ModelBackend | undefined;
  availableModes: ReferenceMode[];
  selectedModel: string;
  onSelectModel: (value: string) => void;
  selectedMode: string;
  onSelectMode: (value: string) => void;
  referenceResolution: number | null;
  onSelectResolution: (value: number) => void;
  modelOptions: SelectOption[];
  modeOptions: SelectOption[];
  resolutionOptions: SelectOption[];
  toggles: Record<string, boolean>;
  toggleLabels: Record<string, string>;
  onToggleParam: (paramId: string, enabled: boolean) => void;
}

export function EditChatHeader({
  session,
  settingsWrapRef,
  renameInputRef,
  renamingSession,
  renameDraft,
  renamingBusy,
  onRenameDraftChange,
  onStartRename,
  onCancelRename,
  onCommitRename,
  showSettings,
  onToggleSettings,
  editCapableModels,
  modelBackends,
  activeBackend,
  availableModes,
  selectedModel,
  onSelectModel,
  selectedMode,
  onSelectMode,
  referenceResolution,
  onSelectResolution,
  modelOptions,
  modeOptions,
  resolutionOptions,
  toggles,
  toggleLabels,
  onToggleParam,
}: EditChatHeaderProps) {
  const { locale, t } = useI18n();

  return (
    <div className="relative flex-none" ref={settingsWrapRef}>
      <header className="flex items-center justify-between gap-2 py-2.5 px-3 border-b border-b-line">
        <div className="surface-row min-w-0">
          <div className="flex flex-col min-w-0">
            {renamingSession ? (
              <form
                className="surface-row edit-chat__rename-form gap-1 min-w-0"
                onSubmit={(event) => {
                  event.preventDefault();
                  onCommitRename();
                }}
              >
                <input
                  ref={renameInputRef}
                  type="text"
                  className="field-control field-control--compact edit-chat__rename-input flex-auto min-w-0 h-[26px] min-h-[26px] py-0.5 px-2 border-accent-line text-xs font-semibold"
                  aria-label={t("Session title")}
                  value={renameDraft}
                  maxLength={80}
                  disabled={renamingBusy}
                  onChange={(event) => onRenameDraftChange(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Escape") {
                      event.preventDefault();
                      onCancelRename();
                    }
                  }}
                />
                <IconButton
                  type="submit"
                  variant="quiet"
                  size="xs"
                  className="edit-chat__rename-btn flex-none text-muted hover:text-ink"
                  label={t("Save")}
                  tooltipPlacement="bottom"
                  disabled={renamingBusy || !renameDraft.trim()}
                >
                  <Check size={14} aria-hidden="true" />
                </IconButton>
                <IconButton
                  variant="quiet"
                  size="xs"
                  className="edit-chat__rename-btn flex-none text-muted hover:text-ink"
                  label={t("Cancel")}
                  tooltipPlacement="bottom"
                  disabled={renamingBusy}
                  onClick={onCancelRename}
                >
                  <X size={14} aria-hidden="true" />
                </IconButton>
              </form>
            ) : (
              <div className="surface-row gap-1 min-w-0">
                <h2 className="u-truncate edit-chat__title m-0 text-xs font-semibold">{session.title}</h2>
                <IconButton
                  variant="quiet"
                  size="xs"
                  className="edit-chat__rename-btn flex-none text-muted hover:text-ink"
                  label={t("Rename session")}
                  tooltipPlacement="bottom"
                  onClick={onStartRename}
                >
                  <Pencil size={13} aria-hidden="true" />
                </IconButton>
              </div>
            )}
            <span className="u-truncate text-2xs text-muted">
              {modelDisplayName(selectedModel || session.model, modelBackends)}{" "}
              ·{" "}
              {referenceResolution === 0
                ? t("Source size")
                : `${referenceResolution}px`}
            </span>
          </div>
        </div>
        <IconButton
          active={showSettings}
          label={t("Settings")}
          tooltipPlacement="bottom"
          aria-expanded={showSettings}
          onClick={onToggleSettings}
        >
          <SlidersHorizontal size={15} aria-hidden="true" />
        </IconButton>
      </header>

      {showSettings && (
        <PopoverMenu
          role="dialog"
          className="edit-chat__settings top-[calc(100%_+_6px)] left-2.5 right-2.5 gap-2.5 p-3"
          aria-label={t("Settings")}
        >
          {editCapableModels.length > 0 && (
            <Field id="edit-settings-model" label={t("Edit model")}>
              <Select
                id="edit-settings-model"
                compact
                value={selectedModel}
                options={modelOptions}
                onChange={onSelectModel}
              />
            </Field>
          )}

          {availableModes.length > 1 && (
            <Field id="edit-settings-mode" label={t("Edit mode")}>
              <Select
                id="edit-settings-mode"
                compact
                value={selectedMode}
                options={modeOptions}
                onChange={onSelectMode}
              />
            </Field>
          )}

          <Field
            id="edit-settings-resolution"
            label={t("Edit working resolution")}
          >
            <Select
              id="edit-settings-resolution"
              compact
              value={String(referenceResolution ?? "")}
              options={resolutionOptions}
              onChange={(next) => onSelectResolution(Number(next))}
            />
          </Field>

          {(activeBackend?.backend_params ?? []).length > 0 && (
            <div className="flex flex-col gap-2 pt-2 border-t border-t-line">
              {(activeBackend?.backend_params ?? []).map((paramId) => (
                <Switch
                  key={paramId}
                  checked={Boolean(toggles[paramId])}
                  onChange={(checked) => onToggleParam(paramId, checked)}
                  label={serviceLabel(
                    toggleLabels[paramId] ?? paramId,
                    locale,
                    t,
                  )}
                />
              ))}
            </div>
          )}
        </PopoverMenu>
      )}
    </div>
  );
}
