import type { Translate } from "../../../i18n";
import type { Dispatch, RefObject, SetStateAction } from "react";
import { LoaderCircle, Pencil, Trash2 } from "lucide-react";
import { Modal } from "../../../components/Modal";
import type { ComparisonRun } from "../../../types/api";

interface ComparisonRunDialogsProps {
  deleteRun: () => Promise<void>;
  deleteRunKeepRef: RefObject<HTMLButtonElement | null>;
  displayedRun: ComparisonRun | null;
  renameRun: () => Promise<void>;
  runAction: "rename" | "delete" | null;
  runActionError: string | null;
  runBusy: boolean;
  runName: string;
  runNameRef: RefObject<HTMLInputElement | null>;
  setRunAction: Dispatch<SetStateAction<"rename" | "delete" | null>>;
  setRunName: Dispatch<SetStateAction<string>>;
  t: Translate;
}

/** Rename and delete confirmations for the selected comparison run. */
export function ComparisonRunDialogs({
  deleteRun,
  deleteRunKeepRef,
  displayedRun,
  renameRun,
  runAction,
  runActionError,
  runBusy,
  runName,
  runNameRef,
  setRunAction,
  setRunName,
  t,
}: ComparisonRunDialogsProps) {
  return (
    <>
      {displayedRun && runAction === "rename" && (
        <Modal
          title={t("Rename comparison")}
          onClose={() => setRunAction(null)}
          closeLabel={t("Cancel")}
          closeDisabled={runBusy}
          initialFocusRef={runNameRef}
          size="sm"
          className="comparison-run-dialog"
        >
          <form
            className="modal__body comparison-run-dialog__body"
            onSubmit={(event) => {
              event.preventDefault();
              void renameRun();
            }}
          >
            <label htmlFor="comparison-run-name">{t("Comparison name")}</label>
            <input
              id="comparison-run-name"
              ref={runNameRef}
              value={runName}
              maxLength={80}
              onChange={(event) => setRunName(event.target.value)}
            />
            {runActionError && (
              <p className="field__error">{runActionError}</p>
            )}
            <footer className="modal__footer">
              <button
                type="button"
                className="button button--secondary"
                disabled={runBusy}
                onClick={() => setRunAction(null)}
              >
                {t("Cancel")}
              </button>
              <button
                type="submit"
                className="button button--primary"
                disabled={runBusy || !runName.trim()}
                aria-busy={runBusy}
              >
                {runBusy ? (
                  <LoaderCircle className="spin" size={15} aria-hidden="true" />
                ) : (
                  <Pencil size={15} aria-hidden="true" />
                )}
                {t("Rename")}
              </button>
            </footer>
          </form>
        </Modal>
      )}

      {displayedRun && runAction === "delete" && (
        <Modal
          title={t("Delete comparison")}
          onClose={() => setRunAction(null)}
          closeLabel={t("Keep")}
          closeDisabled={runBusy}
          size="sm"
          className="comparison-run-dialog"
          initialFocusRef={deleteRunKeepRef}
        >
          <div className="modal__body comparison-run-dialog__body">
            <p>
              {t("Delete this comparison and all of its WebP results?")}
            </p>
            <strong>{displayedRun.name}</strong>
            <small>{t("This cannot be undone.")}</small>
            {runActionError && (
              <p className="field__error">{runActionError}</p>
            )}
            <footer className="modal__footer">
              <button
                type="button"
                className="button button--secondary"
                disabled={runBusy}
                onClick={() => setRunAction(null)}
                ref={deleteRunKeepRef}
              >
                {t("Keep")}
              </button>
              <button
                type="button"
                className="button button--danger"
                disabled={runBusy}
                aria-busy={runBusy}
                onClick={() => void deleteRun()}
              >
                {runBusy ? (
                  <LoaderCircle className="spin" size={15} aria-hidden="true" />
                ) : (
                  <Trash2 size={15} aria-hidden="true" />
                )}
                {t("Delete")}
              </button>
            </footer>
          </div>
        </Modal>
      )}
    </>
  );
}
