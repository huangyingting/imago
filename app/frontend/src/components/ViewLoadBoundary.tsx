import { Component, type ErrorInfo, type ReactNode } from "react";

import { useI18n } from "../i18n";

function ViewLoadFailed({
  error,
  onRetry,
}: {
  error: Error | null;
  onRetry: () => void;
}) {
  const { t } = useI18n();
  const detail = error?.message?.trim();
  return (
    <div className="view-loading view-loading--failed" role="alert">
      <p>{t("This view could not load. Reload to get the latest version.")}</p>
      {detail ? <p className="view-loading__detail">{detail}</p> : null}
      <div className="view-loading__actions">
        <button
          type="button"
          className="button button--primary"
          onClick={() => window.location.reload()}
        >
          {t("Reload")}
        </button>
        <button type="button" className="button" onClick={onRetry}>
          {t("Try again")}
        </button>
      </div>
    </div>
  );
}

/**
 * Catches failed code-split view loads and unexpected render errors so a single
 * view crash degrades into an actionable fallback instead of a blank page.
 */
export class ViewLoadBoundary extends Component<
  { children: ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: unknown) {
    return {
      error: error instanceof Error ? error : new Error(String(error)),
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Studio view render error:", error, info.componentStack);
  }

  private handleRetry = () => {
    this.setState({ error: null });
  };

  render() {
    return this.state.error ? (
      <ViewLoadFailed error={this.state.error} onRetry={this.handleRetry} />
    ) : (
      this.props.children
    );
  }
}
