import type { Translate } from "../../../i18n";
import type { Dispatch, RefObject, SetStateAction } from "react";
import { Pencil, Trash2 } from "lucide-react";
import { Modal } from "../../../components/Modal";
import { Button, ConfirmDialog } from "../../../components/ui";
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
            className="modal__body comparison-run-dialog__body gap-[11px]"
            onSubmit={(event) => {
              event.preventDefault();
              void renameRun();
            }}
          >
            <label className="text-muted text-2xs font-semibold" htmlFor="comparison-run-name">{t("Comparison name")}</label>
            <input className="w-full"
              id="comparison-run-name"
              ref={runNameRef}
              value={runName}
              maxLength={80}
              onChange={(event) => setRunName(event.target.value)}
            />
            {runActionError && (
              <p className="field__error m-0">{runActionError}</p>
            )}
            <footer className="modal__footer mt-2">
              <Button
                variant="secondary"
                disabled={runBusy}
                onClick={() => setRunAction(null)}
              >
                {t("Cancel")}
              </Button>
              <Button
                type="submit"
                variant="primary"
                busy={runBusy}
                disabled={!runName.trim()}
                icon={<Pencil size={15} aria-hidden="true" />}
              >
                {t("Rename")}
              </Button>
            </footer>
          </form>
        </Modal>
      )}

      {displayedRun && runAction === "delete" && (
        <ConfirmDialog
          title={t("Delete comparison")}
          onClose={() => setRunAction(null)}
          onConfirm={() => void deleteRun()}
          cancelLabel={t("Keep")}
          confirmLabel={t("Delete")}
          confirmIcon={<Trash2 size={15} aria-hidden="true" />}
          busy={runBusy}
          error={runActionError}
          className="comparison-run-dialog"
          bodyClassName="comparison-run-dialog__body gap-[11px]"
          cancelButtonRef={deleteRunKeepRef}
        >
          <p className="m-0">
            {t("Delete this comparison and all of its WebP results?")}
          </p>
          <strong>{displayedRun.name}</strong>
          <small className="m-0 text-muted">{t("This cannot be undone.")}</small>
        </ConfirmDialog>
      )}
    </>
  );
}
