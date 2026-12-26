import { Check, Pencil, SlidersHorizontal, X } from "lucide-react";
import type { RefObject } from "react";

import type { SelectOption } from "../../../components/Select";
import { serviceLabel, useI18n } from "../../../i18n";
import type {
  EditSession,
  ModelBackend,
  ReferenceMode,
} from "../../../types/api";
import { Select, Tooltip } from "../../../ui";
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
                <Tooltip label={t("Save")} placement="bottom">
                  <button
                    type="submit"
                    className="icon-button icon-button--quiet icon-button--xs edit-chat__rename-btn flex-none text-muted hover:text-ink"
                    aria-label={t("Save")}
                    disabled={renamingBusy || !renameDraft.trim()}
                  >
                    <Check size={14} aria-hidden="true" />
                  </button>
                </Tooltip>
                <Tooltip label={t("Cancel")} placement="bottom">
                  <button
                    type="button"
                    className="icon-button icon-button--quiet icon-button--xs edit-chat__rename-btn flex-none text-muted hover:text-ink"
                    aria-label={t("Cancel")}
                    disabled={renamingBusy}
                    onClick={onCancelRename}
                  >
                    <X size={14} aria-hidden="true" />
                  </button>
                </Tooltip>
              </form>
            ) : (
              <div className="surface-row gap-1 min-w-0">
                <h2 className="u-truncate edit-chat__title m-0 text-xs font-semibold">{session.title}</h2>
                <Tooltip label={t("Rename session")} placement="bottom">
                  <button
                    type="button"
                    className="icon-button icon-button--quiet icon-button--xs edit-chat__rename-btn flex-none text-muted hover:text-ink"
                    aria-label={t("Rename session")}
                    onClick={onStartRename}
                  >
                    <Pencil size={13} aria-hidden="true" />
                  </button>
                </Tooltip>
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
        <Tooltip label={t("Settings")} placement="bottom">
          <button
            type="button"
            className={`icon-button ${showSettings ? "is-active" : ""}`}
            aria-expanded={showSettings}
            aria-label={t("Settings")}
            onClick={onToggleSettings}
          >
            <SlidersHorizontal size={15} aria-hidden="true" />
          </button>
        </Tooltip>
      </header>

      {showSettings && (
        <div
          className="popover-menu edit-chat__settings top-[calc(100%_+_6px)] left-2.5 right-2.5 gap-2.5 p-3"
          role="dialog"
          aria-label={t("Settings")}
        >
          {editCapableModels.length > 0 && (
            <div className="workflow-field gap-1 text-xs text-ink-soft">
              <label htmlFor="edit-settings-model">{t("Edit model")}</label>
              <Select
                id="edit-settings-model"
                compact
                value={selectedModel}
                options={modelOptions}
                onChange={onSelectModel}
              />
            </div>
          )}

          {availableModes.length > 1 && (
            <div className="workflow-field gap-1 text-xs text-ink-soft">
              <label htmlFor="edit-settings-mode">{t("Edit mode")}</label>
              <Select
                id="edit-settings-mode"
                compact
                value={selectedMode}
                options={modeOptions}
                onChange={onSelectMode}
              />
            </div>
          )}

          <div className="workflow-field gap-1 text-xs text-ink-soft">
            <label htmlFor="edit-settings-resolution">
              {t("Edit working resolution")}
            </label>
            <Select
              id="edit-settings-resolution"
              compact
              value={String(referenceResolution ?? "")}
              options={resolutionOptions}
              onChange={(next) => onSelectResolution(Number(next))}
            />
          </div>

          {(activeBackend?.backend_params ?? []).length > 0 && (
            <div className="flex flex-col gap-2 pt-2 border-t border-t-line">
              {(activeBackend?.backend_params ?? []).map((paramId) => (
                <label key={paramId} className="inline-flex items-center gap-2 text-sm text-ink cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(toggles[paramId])}
                    onChange={(event) =>
                      onToggleParam(paramId, event.target.checked)
                    }
                  />
                  <span>
                    {serviceLabel(toggleLabels[paramId] ?? paramId, locale, t)}
                  </span>
                </label>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
