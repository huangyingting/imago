import { Component, type ReactNode } from "react";

import { useI18n } from "../i18n";

function ViewLoadFailed() {
  const { t } = useI18n();
  return (
    <div className="view-loading view-loading--failed" role="alert">
      <p>{t("This view could not load. Reload to get the latest version.")}</p>
      <button
        type="button"
        className="button button--primary"
        onClick={() => window.location.reload()}
      >
        {t("Reload")}
      </button>
    </div>
  );
}

/**
 * Catches a failed code-split view load. A tab opened before a deploy asks for
 * chunks the new release replaced; without this the whole app goes blank.
 */
export class ViewLoadBoundary extends Component<
  { children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    return this.state.failed ? <ViewLoadFailed /> : this.props.children;
  }
}
