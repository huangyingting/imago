import {
  GitBranch,
  LoaderCircle,
  RotateCcw,
  Sparkles,
  Trash2,
} from "lucide-react";

import { useI18n } from "../../../i18n";
import { isActiveState } from "../../../lib/jobs";
import type { EditSessionTurn } from "../../../types/api";
import { Badge, Notice, Tooltip } from "../../../ui";
import { referenceThumbnailUrl } from "../../../lib/images";
import { DRIFT_WARNING_DEPTH, QUICK_EDIT_PROMPTS } from "../domain";

export interface EditTurnThreadProps {
  turns: EditSessionTurn[];
  selectedTurnId: string | null;
  sendingTurn: boolean;
  promotingTurnId: string | null;
  deletingTurnId: string | null;
  confirmDeleteTurnId: string | null;
  onSelectTurn: (turnId: string) => void;
  onPickQuickPrompt: (prompt: string) => void;
  onContinueFromTurn: (turnId: string) => void;
  onRetryTurn: (turn: EditSessionTurn) => void;
  onPromoteTurn: (turn: EditSessionTurn) => void;
  onRequestDeleteTurn: (turnId: string) => void;
  onCancelDeleteTurn: () => void;
  onConfirmDeleteTurn: (turn: EditSessionTurn) => void;
}

export function EditTurnThread({
  turns,
  selectedTurnId,
  sendingTurn,
  promotingTurnId,
  deletingTurnId,
  confirmDeleteTurnId,
  onSelectTurn,
  onPickQuickPrompt,
  onContinueFromTurn,
  onRetryTurn,
  onPromoteTurn,
  onRequestDeleteTurn,
  onCancelDeleteTurn,
  onConfirmDeleteTurn,
}: EditTurnThreadProps) {
  const { t } = useI18n();

  return (
    <div className="edit-thread">
      {turns.length === 0 ? (
        <div className="edit-thread__welcome">
          <p>
            {t(
              "Describe how you want to modify this image. Each turn builds on your active version, or you can branch from the original at any time.",
            )}
          </p>
          <div className="surface-row surface-row--wrap surface-row--tight edit-quick-chips">
            {QUICK_EDIT_PROMPTS.map((chip) => (
              <button
                key={chip.key}
                type="button"
                className="chip chip--sm chip--accent chip--mono workflow-token-chip"
                onClick={() => onPickQuickPrompt(chip.prompt)}
              >
                {t(chip.key)}
              </button>
            ))}
          </div>
        </div>
      ) : (
        turns.map((turn) => {
          const selected = selectedTurnId === turn.id;
          const parentTurn = turn.parent_turn_id
            ? turns.find((item) => item.id === turn.parent_turn_id)
            : null;
          const retriedFromTurn = turn.retried_from_turn_id
            ? turns.find((item) => item.id === turn.retried_from_turn_id)
            : null;
          const promotedOk = turn.promoted_jobs.some(
            (job) => job.state === "succeeded",
          );
          return (
            <article
              key={turn.id}
              className={`surface-item edit-turn ${selected ? "is-selected" : ""} is-${turn.state}`}
              onClick={() => onSelectTurn(turn.id)}
            >
              <div className="edit-turn__head">
                <div className="edit-turn__meta-group">
                  <span className="edit-turn__badge">
                    {t("Turn #{index}", { index: turn.index })}
                  </span>
                  <span className="edit-turn__origin">
                    {parentTurn
                      ? t("from #{index}", { index: parentTurn.index })
                      : t("from Original")}
                  </span>
                  {retriedFromTurn && (
                    <span className="edit-turn__meta">
                      {t("Retried from #{index}", {
                        index: retriedFromTurn.index,
                      })}
                    </span>
                  )}
                  <span className="edit-turn__meta">
                    {turn.reference_resolution}px
                  </span>
                  {turn.chain_depth >= DRIFT_WARNING_DEPTH && (
                    <span className="edit-turn__meta">
                      {t("Depth {depth}", {
                        depth: turn.chain_depth,
                      })}
                    </span>
                  )}
                  {turn.mask_reference_id && (
                    <span className="edit-turn__meta">{t("Masked")}</span>
                  )}
                  {promotedOk && (
                    <Badge tone="teal" mono>
                      4K
                    </Badge>
                  )}
                </div>

                <div
                  className="edit-turn__actions"
                  onClick={(event) => event.stopPropagation()}
                >
                  {turn.state === "succeeded" && (
                    <Tooltip label={t("Continue from here")} placement="top">
                      <button
                        type="button"
                        className="icon-button icon-button--quiet icon-button--xs edit-turn__icon-btn"
                        aria-label={t("Continue from here")}
                        onClick={() => onContinueFromTurn(turn.id)}
                      >
                        <GitBranch size={13} aria-hidden="true" />
                      </button>
                    </Tooltip>
                  )}
                  <Tooltip label={t("Retry with new seed")} placement="top">
                    <button
                      type="button"
                      className="icon-button icon-button--quiet icon-button--xs edit-turn__icon-btn"
                      aria-label={t("Retry with new seed")}
                      disabled={sendingTurn}
                      onClick={() => onRetryTurn(turn)}
                    >
                      <RotateCcw size={13} aria-hidden="true" />
                    </button>
                  </Tooltip>
                  {turn.state === "succeeded" && turn.draft && !promotedOk && (
                    <Tooltip label={t("Finish 4K")} placement="top">
                      <button
                        type="button"
                        className="icon-button icon-button--quiet icon-button--xs edit-turn__icon-btn"
                        aria-label={t("Finish 4K")}
                        disabled={promotingTurnId === turn.id}
                        onClick={() => onPromoteTurn(turn)}
                      >
                        <Sparkles size={13} aria-hidden="true" />
                      </button>
                    </Tooltip>
                  )}
                  {confirmDeleteTurnId === turn.id ? (
                    <button
                      type="button"
                      className="button button--danger button--small edit-turn__delete-confirm"
                      disabled={deletingTurnId === turn.id}
                      onBlur={onCancelDeleteTurn}
                      onClick={() => onConfirmDeleteTurn(turn)}
                    >
                      {t("Delete")}
                    </button>
                  ) : (
                    <Tooltip label={t("Delete turn")} placement="top">
                      <button
                        type="button"
                        className="icon-button icon-button--quiet icon-button--xs icon-button--danger edit-turn__icon-btn"
                        aria-label={t("Delete turn")}
                        disabled={deletingTurnId === turn.id}
                        onClick={() => onRequestDeleteTurn(turn.id)}
                      >
                        <Trash2 size={13} aria-hidden="true" />
                      </button>
                    </Tooltip>
                  )}
                </div>
              </div>

              <p className="edit-turn__instruction">{turn.instruction}</p>

              {turn.extra_reference_ids.length > 0 && (
                <div className="surface-row surface-row--wrap surface-row--tight edit-turn__refs">
                  {turn.extra_reference_ids.map((refId, idx) => (
                    <span key={refId} className="chip chip--sm edit-turn__ref-chip">
                      <img
                        className="media-cover"
                        src={referenceThumbnailUrl(refId)}
                        alt={`ref ${idx + 2}`}
                      />
                      <span>{`{{ref${idx + 2}}}`}</span>
                    </span>
                  ))}
                </div>
              )}

              {isActiveState(turn.state) ? (
                <div className="edit-turn__status">
                  <LoaderCircle
                    size={13}
                    className="spin"
                    aria-hidden="true"
                  />
                  <span>
                    {turn.state === "running"
                      ? t("Generating edit…")
                      : t("Queued…")}
                  </span>
                </div>
              ) : turn.error ? (
                <Notice tone="danger" compact role="alert">
                  {turn.error}
                </Notice>
              ) : null}
            </article>
          );
        })
      )}
    </div>
  );
}
