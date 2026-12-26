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
    <div className="edit-chat__head-wrap" ref={settingsWrapRef}>
      <header className="edit-chat__head">
        <div className="surface-row edit-chat__head-left">
          <div className="edit-chat__head-meta">
            {renamingSession ? (
              <form
                className="surface-row edit-chat__rename-form"
                onSubmit={(event) => {
                  event.preventDefault();
                  onCommitRename();
                }}
              >
                <input
                  ref={renameInputRef}
                  type="text"
                  className="field-control field-control--compact edit-chat__rename-input"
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
                    className="icon-button icon-button--quiet icon-button--xs edit-chat__rename-btn"
                    aria-label={t("Save")}
                    disabled={renamingBusy || !renameDraft.trim()}
                  >
                    <Check size={14} aria-hidden="true" />
                  </button>
                </Tooltip>
                <Tooltip label={t("Cancel")} placement="bottom">
                  <button
                    type="button"
                    className="icon-button icon-button--quiet icon-button--xs edit-chat__rename-btn"
                    aria-label={t("Cancel")}
                    disabled={renamingBusy}
                    onClick={onCancelRename}
                  >
                    <X size={14} aria-hidden="true" />
                  </button>
                </Tooltip>
              </form>
            ) : (
              <div className="surface-row edit-chat__title-row">
                <h2 className="u-truncate edit-chat__title">{session.title}</h2>
                <Tooltip label={t("Rename session")} placement="bottom">
                  <button
                    type="button"
                    className="icon-button icon-button--quiet icon-button--xs edit-chat__rename-btn"
                    aria-label={t("Rename session")}
                    onClick={onStartRename}
                  >
                    <Pencil size={13} aria-hidden="true" />
                  </button>
                </Tooltip>
              </div>
            )}
            <span className="u-truncate edit-chat__subtitle">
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
          className="popover-menu edit-chat__settings"
          role="dialog"
          aria-label={t("Settings")}
        >
          {editCapableModels.length > 0 && (
            <div className="workflow-field">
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
            <div className="workflow-field">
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

          <div className="workflow-field">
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
            <div className="workflow-toggles">
              {(activeBackend?.backend_params ?? []).map((paramId) => (
                <label key={paramId} className="workflow-check">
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
