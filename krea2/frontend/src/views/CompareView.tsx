import {
  CircleAlert,
  GitCompareArrows,
  Image as ImageIcon,
  LoaderCircle,
  Play,
  RefreshCw,
  Settings2,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type CSSProperties,
} from "react";

import { Select } from "../components/Select";
import type { NotificationInput } from "../hooks/useNotifications";
import { useI18n } from "../i18n";
import { api, errorMessage } from "../lib/api";
import type {
  ComparisonCategory,
  ComparisonKind,
  ComparisonLoraTarget,
  ComparisonOptions,
  ComparisonPlan,
  ComparisonPrompt,
  ComparisonRun,
  ComparisonRunState,
  ComparisonRunSummary,
  ComparisonSamplingProfile,
  ComparisonSubmission,
  ComparisonSuite,
  Sampler,
  Scheduler,
} from "../types/api";

const ACTIVE_POLL_MS = 2_500;
const PREVIEW_DELAY_MS = 80;

interface CompareViewProps {
  onNotify: (input: NotificationInput) => void;
}

function targetLabel(
  target: ComparisonLoraTarget,
  locale: string,
): string {
  const translated = target.translations?.[locale]?.label;
  return translated
    || (locale === "zh-CN" ? target.native_label : undefined)
    || target.label;
}

function categoryLabel(
  category: ComparisonCategory,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    model: t("Models"),
    style: t("Style LoRA"),
    character: t("Character LoRA"),
    "human-control": t("Human control"),
    "image-control": t("Image control"),
    other: t("Other LoRA"),
  }[category];
}

function stateLabel(
  state: ComparisonRunState,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    queued: t("Queued"),
    running: t("Rendering…"),
    succeeded: t("Complete"),
    failed: t("Failed"),
    missing: t("Unavailable"),
  }[state];
}

function promptLabel(prompt: ComparisonPrompt, locale: string): string {
  return locale === "zh-CN" ? prompt.native_label : prompt.label;
}

function purposeLabel(prompt: ComparisonPrompt, locale: string): string {
  return locale === "zh-CN" ? prompt.purpose_zh : prompt.purpose;
}

function formatRunDate(value: string, locale: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : new Intl.DateTimeFormat(locale, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      }).format(date);
}

function protocolLabel(
  protocol: ComparisonSuite,
  t: ReturnType<typeof useI18n>["t"],
): string {
  return {
    quick: t("Quick"),
    standard: t("Standard"),
    deep: t("Deep"),
  }[protocol];
}

function runSummary(run: ComparisonRun): ComparisonRunSummary {
  const { cases, schema: _schema, ...summary } = run;
  return {
    ...summary,
    case_count: cases.length,
    job_count: cases.reduce(
      (count, item) => count + item.variants.length,
      0,
    ),
  };
}

function ResultGrid({
  run,
}: {
  run: ComparisonRun;
}) {
  const { locale, t } = useI18n();
  const columns = Math.max(
    1,
    ...run.cases.map((item) => item.variants.length),
  );
  const profileName = (
    locale === "zh-CN"
      ? run.profile?.native_label
      : run.profile?.label
  ) ?? categoryLabel(run.category, t);
  const style = {
    "--comparison-columns": columns,
  } as CSSProperties;

  return (
    <div className="comparison-grid-scroll">
      <div className="comparison-grid" style={style}>
        {run.cases.flatMap((item, caseIndex) =>
          item.variants.map((variant, variantIndex) => (
            <figure
              className="comparison-grid__cell"
              data-state={variant.state}
              key={`${item.id}:${variant.id}`}
            >
              {variant.image ? (
                <a
                  className="comparison-grid__image"
                  href={variant.image.urls.image}
                  target="_blank"
                  rel="noreferrer"
                  aria-label={t("Open {label} result", {
                    label: variant.label,
                  })}
                >
                  <img
                    src={`${variant.image.urls.thumbnail}?max_side=1024&rev=${encodeURIComponent(variant.image.revision)}`}
                    alt={variant.label}
                    loading="lazy"
                  />
                </a>
              ) : (
                <div
                  className="comparison-grid__pending"
                  data-state={variant.state}
                >
                  {variant.state === "failed" || variant.state === "missing" ? (
                    <CircleAlert size={24} aria-hidden="true" />
                  ) : variant.state === "running" ? (
                    <LoaderCircle className="spin" size={24} aria-hidden="true" />
                  ) : (
                    <ImageIcon size={24} aria-hidden="true" />
                  )}
                  <span>
                    {variant.job?.error
                      || (variant.state === "queued"
                        ? t("Waiting for a slot")
                        : stateLabel(variant.state, t))}
                  </span>
                </div>
              )}

              <figcaption className="comparison-grid__overlay">
                <div className="comparison-grid__variant">
                  <strong>{variant.label}</strong>
                  <span data-state={variant.state}>
                    {stateLabel(variant.state, t)}
                  </span>
                </div>
                <div className="comparison-grid__explanation">
                  <span className="comparison-grid__index">
                    {String(caseIndex + 1).padStart(2, "0")}
                    {" · "}
                    {promptLabel(item.prompt, locale)}
                    {item.trigger ? ` · ${item.trigger}` : ""}
                  </span>
                  <b>{purposeLabel(item.prompt, locale)}</b>
                  <span>
                    {variantIndex === 0
                      ? (
                        run.kind === "lora"
                          ? t("Baseline · LoRA off")
                          : t("Base checkpoint")
                      )
                      : t("Only the target changes")}
                    {" · "}
                    {profileName}
                    {" · "}
                    {protocolLabel(run.protocol ?? run.suite, t)}
                  </span>
                  <span>
                    {item.sampler}/{item.scheduler}
                    {" · "}
                    {t("seed {seed}", { seed: item.seed })}
                  </span>
                  <details>
                    <summary>{t("View prompt")}</summary>
                    <p lang={item.prompt.language === "zh" ? "zh-CN" : "en"}>
                      {item.prompt.prompt}
                    </p>
                    <small>
                      {t("Fixed: effective prompt, seed, dimensions, steps and sampling")}
                    </small>
                  </details>
                </div>
              </figcaption>
            </figure>
          )),
        )}
      </div>
    </div>
  );
}

export function CompareView({ onNotify }: CompareViewProps) {
  const { locale, t } = useI18n();
  const [options, setOptions] = useState<ComparisonOptions | null>(null);
  const [runs, setRuns] = useState<ComparisonRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [run, setRun] = useState<ComparisonRun | null>(null);
  const [preview, setPreview] = useState<ComparisonPlan | null>(null);
  const [previewDraftKey, setPreviewDraftKey] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const [kind, setKind] = useState<ComparisonKind>("lora");
  const [baseModel, setBaseModel] = useState("");
  const [targetModel, setTargetModel] = useState("");
  const [targetLora, setTargetLora] = useState("");
  const [protocol, setProtocol] = useState<ComparisonSuite>("quick");
  const [samplingProfile, setSamplingProfile] =
    useState<ComparisonSamplingProfile>("canonical");
  const [overrideSampling, setOverrideSampling] = useState(false);
  const [sampler, setSampler] = useState<Sampler>("euler");
  const [scheduler, setScheduler] = useState<Scheduler>("beta");
  const [size, setSize] = useState<1024 | 2048>(1024);
  const [steps, setSteps] = useState(8);
  const [includeSensitive, setIncludeSensitive] = useState(false);
  const [customStrength, setCustomStrength] = useState(false);
  const [strength, setStrength] = useState(1);

  const loadIndex = useCallback(
    async (signal?: AbortSignal) => {
      const response = await api.comparisons(signal);
      setOptions(response.options);
      setRuns(response.runs);
      setSelectedRunId((current) =>
        current && response.runs.some((item) => item.id === current)
          ? current
          : (response.runs[0]?.id ?? null),
      );
      setLoadError(null);
      return response;
    },
    [],
  );

  useEffect(() => {
    const controller = new AbortController();
    loadIndex(controller.signal)
      .catch((error) => {
        if (!controller.signal.aborted) {
          setLoadError(errorMessage(error, locale));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [loadIndex, locale]);

  useEffect(() => {
    if (!options) return;
    const preferred = options.models.includes(baseModel)
      ? baseModel
      : options.default_model;
    const resolvedBase = options.models.includes(preferred)
      ? preferred
      : (options.models[0] ?? "");
    setBaseModel(resolvedBase);
    setTargetModel((current) =>
      options.models.includes(current) && current !== resolvedBase
        ? current
        : (options.models.find((model) => model !== resolvedBase) ?? ""),
    );
    setTargetLora((current) =>
      options.loras.some((target) => target.id === current)
        ? current
        : (options.loras.find((target) =>
            !target.sensitive
            && target.evaluation.status !== "invalid"
          )?.id
          ?? options.loras[0]?.id
          ?? ""),
    );
  }, [baseModel, options]);

  useEffect(() => {
    if (!selectedRunId) {
      setRun(null);
      return;
    }
    setRun((current) =>
      current?.id === selectedRunId ? current : null
    );
    let timer: number | undefined;
    let stopped = false;
    let controller = new AbortController();
    const refresh = async () => {
      try {
        const response = await api.comparison(
          selectedRunId,
          controller.signal,
        );
        if (stopped) return;
        setRun(response.run);
        setRuns((current) => {
          const summary = runSummary(response.run);
          return current.some((item) => item.id === summary.id)
            ? current.map((item) =>
                item.id === summary.id ? summary : item
              )
            : [summary, ...current];
        });
        if (
          response.run.progress.state === "queued"
          || response.run.progress.state === "running"
        ) {
          timer = window.setTimeout(() => {
            controller = new AbortController();
            void refresh();
          }, ACTIVE_POLL_MS);
        }
      } catch (error) {
        if (!controller.signal.aborted && !stopped) {
          setLoadError(errorMessage(error, locale));
        }
      }
    };
    void refresh();
    return () => {
      stopped = true;
      controller.abort();
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [locale, selectedRunId]);

  const selectedTarget = useMemo(
    () => options?.loras.find((target) => target.id === targetLora) ?? null,
    [options, targetLora],
  );

  const draft = useMemo<ComparisonSubmission | null>(() => {
    if (
      !options
      || !baseModel
      || (kind === "model" ? !targetModel : !targetLora)
    ) {
      return null;
    }
    return {
      kind,
      base_model: baseModel,
      ...(kind === "model"
        ? { target_model: targetModel }
        : {
            target_lora: targetLora,
            ...(customStrength ? { strengths: [strength] } : {}),
          }),
      protocol,
      sampling_profile: samplingProfile,
      width: size,
      height: size,
      include_sensitive: includeSensitive,
      ...(overrideSampling
        ? { sampler, scheduler, steps }
        : {}),
    };
  }, [
    baseModel,
    customStrength,
    includeSensitive,
    kind,
    options,
    overrideSampling,
    protocol,
    sampler,
    samplingProfile,
    scheduler,
    size,
    steps,
    strength,
    targetLora,
    targetModel,
  ]);
  const draftKey = useMemo(
    () => draft ? JSON.stringify(draft) : null,
    [draft],
  );

  useEffect(() => {
    setPreview(null);
    setPreviewDraftKey(null);
    setPreviewError(null);
    if (!draft || !draftKey) return;
    const requestKey = draftKey;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setPreviewing(true);
      api.previewComparison(draft, controller.signal)
        .then((response) => {
          if (!controller.signal.aborted) {
            setPreview(response.preview);
            setPreviewDraftKey(requestKey);
          }
        })
        .catch((error) => {
          if (!controller.signal.aborted) {
            setPreviewError(errorMessage(error, locale));
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) setPreviewing(false);
        });
    }, PREVIEW_DELAY_MS);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [draft, draftKey, locale]);

  const selectTargetLora = (value: string) => {
    setTargetLora(value);
    const target = options?.loras.find((item) => item.id === value);
    setIncludeSensitive(Boolean(target?.sensitive));
    if (target) setStrength(target.default_strength);
    const protocols = target?.evaluation.profile?.protocols;
    if (protocols && !protocols.includes(protocol)) {
      setProtocol(protocols[0] ?? "quick");
    }
  };

  const refreshIndex = async () => {
    setRefreshing(true);
    try {
      await loadIndex();
    } catch (error) {
      setLoadError(errorMessage(error, locale));
    } finally {
      setRefreshing(false);
    }
  };

  const submit = async () => {
    if (
      !draft
      || !draftKey
      || previewDraftKey !== draftKey
      || !preview?.fingerprint
    ) {
      return;
    }
    setSubmitting(true);
    try {
      const response = await api.createComparison({
        ...draft,
        preview_fingerprint: preview.fingerprint,
      });
      setRun(response.run);
      setSelectedRunId(response.run.id);
      setRuns((current) => [
        runSummary(response.run),
        ...current.filter((item) => item.id !== response.run.id),
      ]);
      onNotify({
        key: `comparison:${response.run.id}`,
        tone: "success",
        title: t("Comparison queued"),
        description: response.run.name,
      });
    } catch (error) {
      onNotify({
        tone: "error",
        title: t("Could not queue comparison"),
        description: errorMessage(error, locale),
      });
    } finally {
      setSubmitting(false);
    }
  };

  const profile = preview?.profile ?? selectedTarget?.evaluation.profile;
  const supportedProtocols = profile?.protocols
    ?? (kind === "model" ? (["quick", "standard", "deep"] as ComparisonSuite[]) : []);
  const canSubmit = Boolean(
    draft
    && preview?.fingerprint
    && previewDraftKey === draftKey
    && !previewError
    && (!selectedTarget?.sensitive || includeSensitive)
    && (
      kind === "model"
      || selectedTarget?.evaluation.status !== "invalid"
    )
    && (
      kind === "model"
      || !customStrength
      || (
        selectedTarget
        && Number.isFinite(strength)
        && strength !== 0
        && strength >= selectedTarget.min_strength
        && strength <= selectedTarget.max_strength
      )
    )
    && (
      !overrideSampling
      || (Number.isInteger(steps) && steps >= 1 && steps <= 100)
    ),
  );

  return (
    <div className="comparison">
      <h1 className="sr-only">{t("Compare")}</h1>
      <aside className="comparison__rail">
        <section className="comparison-planner" aria-labelledby="comparison-planner-title">
          <header className="comparison-planner__head">
            <span className="comparison-planner__icon" aria-hidden="true">
              <GitCompareArrows size={18} />
            </span>
            <div>
              <h2 id="comparison-planner-title">{t("New comparison")}</h2>
              <p>{t("Change one thing. Keep every paired render identical.")}</p>
            </div>
          </header>

          <div className="comparison-planner__body">
            <div className="field">
              <div className="field__label-row">
                <label>{t("Compare")}</label>
              </div>
              <div className="segmented comparison-planner__kind">
                {(["lora", "model"] as ComparisonKind[]).map((value) => (
                  <button
                    type="button"
                    className={`segmented__option ${kind === value ? "is-active" : ""}`}
                    aria-pressed={kind === value}
                    onClick={() => {
                      setKind(value);
                      setIncludeSensitive(
                        value === "lora" && Boolean(selectedTarget?.sensitive),
                      );
                    }}
                    key={value}
                  >
                    {value === "lora" ? t("LoRA") : t("Models")}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <div className="field__label-row">
                <label htmlFor="comparison-base-model">{t("Base model")}</label>
              </div>
              <Select
                id="comparison-base-model"
                value={baseModel}
                onChange={setBaseModel}
                disabled={!options?.models.length}
                options={(options?.models ?? []).map((model) => ({
                  value: model,
                  label: model,
                }))}
              />
            </div>

            {kind === "model" ? (
              <div className="field">
                <div className="field__label-row">
                  <label htmlFor="comparison-target-model">{t("Target model")}</label>
                </div>
                <Select
                  id="comparison-target-model"
                  value={targetModel}
                  onChange={setTargetModel}
                  disabled={!options?.models.length}
                  options={(options?.models ?? [])
                    .filter((model) => model !== baseModel)
                    .map((model) => ({ value: model, label: model }))}
                />
              </div>
            ) : (
              <div className="field">
                <div className="field__label-row">
                  <label htmlFor="comparison-target-lora">{t("Target LoRA")}</label>
                </div>
                <Select
                  id="comparison-target-lora"
                  value={targetLora}
                  onChange={selectTargetLora}
                  disabled={!options?.loras.length}
                  options={(options?.loras ?? []).map((target) => ({
                    value: target.id,
                    label: targetLabel(target, locale),
                    hint: `${
                      categoryLabel(target.category, t)
                    } · ${
                      target.evaluation.profile?.[
                        locale === "zh-CN" ? "native_label" : "label"
                      ] ?? t("Unprofiled")
                    }`,
                  }))}
                />
                {selectedTarget && (
                  <p className="field__hint">
                    {selectedTarget.translations?.[locale]?.description
                      || selectedTarget.description}
                  </p>
                )}
              </div>
            )}

            <div className="field">
              <div className="field__label-row">
                <label>{t("Evaluation depth")}</label>
              </div>
              <div className="segmented comparison-planner__suite">
                {(["quick", "standard", "deep"] as ComparisonSuite[]).map((value) => (
                  <button
                    type="button"
                    className={`segmented__option ${protocol === value ? "is-active" : ""}`}
                    aria-pressed={protocol === value}
                    disabled={!supportedProtocols.includes(value)}
                    onClick={() => setProtocol(value)}
                    key={value}
                  >
                    {protocolLabel(value, t)}
                  </button>
                ))}
              </div>
            </div>

            <div
              className="comparison-profile"
              data-status={selectedTarget?.evaluation.status}
            >
              {previewing ? (
                <span>
                  <LoaderCircle className="spin" size={14} aria-hidden="true" />
                  {t("Building evaluation plan…")}
                </span>
              ) : preview ? (
                <>
                  <strong>
                    {locale === "zh-CN"
                      ? preview.profile?.native_label
                      : preview.profile?.label}
                  </strong>
                  <span>
                    {preview.cases.length} {t("scenarios")}
                    {" · "}
                    {preview.render_count} {t("renders")}
                    {" · "}
                    {((preview.pixel_count ?? 0) / 1_000_000).toFixed(1)} MP
                  </span>
                  <small>
                    {t("Coverage")}: {
                      Object.entries(preview.coverage?.axes ?? {})
                        .filter(([, values]) => values.length > 1)
                        .map(([axis, values]) => `${axis} ${values.length}`)
                        .join(" · ")
                    }
                  </small>
                </>
              ) : previewError ? (
                <>
                  <strong>{t("Evaluation plan unavailable")}</strong>
                  <small>{previewError}</small>
                </>
              ) : null}
            </div>

            <details className="comparison-advanced">
              <summary>
                <Settings2 size={15} aria-hidden="true" />
                {t("Evaluation settings")}
              </summary>
              <div className="comparison-advanced__body">
                <div className="field">
                  <div className="field__label-row">
                    <label htmlFor="comparison-sampling">{t("Sampling coverage")}</label>
                  </div>
                  <Select
                    id="comparison-sampling"
                    value={samplingProfile}
                    onChange={(value) => {
                      const next = value as ComparisonSamplingProfile;
                      setSamplingProfile(next);
                      if (next === "robustness") {
                        setOverrideSampling(false);
                      }
                    }}
                    options={[
                      { value: "canonical", label: t("Canonical profile") },
                      { value: "robustness", label: t("Sampling robustness") },
                    ]}
                  />
                </div>
                {samplingProfile === "canonical" && (
                  <label className="field__switch">
                    <input
                      type="checkbox"
                      checked={overrideSampling}
                      onChange={(event) => setOverrideSampling(event.target.checked)}
                    />
                    <span>{t("Override profile sampling")}</span>
                  </label>
                )}
                {samplingProfile === "canonical" && overrideSampling && (
                  <>
                    <div className="comparison-advanced__pair">
                      <div className="field">
                        <div className="field__label-row">
                          <label htmlFor="comparison-sampler">{t("Sampler")}</label>
                        </div>
                        <Select
                          id="comparison-sampler"
                          value={sampler}
                          onChange={(value) => setSampler(value as Sampler)}
                          options={(["euler", "er_sde", "euler_ancestral", "heunpp2"] as Sampler[])
                            .map((value) => ({ value, label: value }))}
                        />
                      </div>
                      <div className="field">
                        <div className="field__label-row">
                          <label htmlFor="comparison-scheduler">{t("Scheduler")}</label>
                        </div>
                        <Select
                          id="comparison-scheduler"
                          value={scheduler}
                          onChange={(value) => setScheduler(value as Scheduler)}
                          options={(["beta", "simple", "normal", "sgm_uniform"] as Scheduler[])
                            .map((value) => ({ value, label: value }))}
                        />
                      </div>
                    </div>
                    <div className="field">
                      <div className="field__label-row">
                        <label htmlFor="comparison-steps">{t("Steps")}</label>
                      </div>
                      <input
                        id="comparison-steps"
                        type="number"
                        min={1}
                        max={100}
                        value={steps}
                        onChange={(event) => setSteps(Number(event.target.value))}
                      />
                    </div>
                  </>
                )}
                <div className="field">
                  <div className="field__label-row">
                    <label>{t("Image size")}</label>
                  </div>
                  <div className="segmented">
                    {([1024, 2048] as const).map((value) => (
                      <button
                        type="button"
                        className={`segmented__option ${size === value ? "is-active" : ""}`}
                        aria-pressed={size === value}
                        onClick={() => setSize(value)}
                        key={value}
                      >
                        {value}
                      </button>
                    ))}
                  </div>
                </div>
                {kind === "lora" && selectedTarget && (
                  <div className="field">
                    <label className="field__switch">
                      <input
                        type="checkbox"
                        checked={customStrength}
                        onChange={(event) => setCustomStrength(event.target.checked)}
                      />
                      <span>{t("Use one custom strength")}</span>
                    </label>
                    {customStrength && (
                      <input
                        aria-label={t("Custom LoRA strength")}
                        type="number"
                        min={selectedTarget.min_strength}
                        max={selectedTarget.max_strength}
                        step={0.05}
                        value={strength}
                        onChange={(event) => setStrength(Number(event.target.value))}
                      />
                    )}
                  </div>
                )}
                {(profile?.supports_sensitive || selectedTarget?.sensitive) && (
                  <label className="field__switch">
                    <input
                      type="checkbox"
                      checked={includeSensitive}
                      onChange={(event) => {
                        const checked = event.target.checked;
                        if (selectedTarget?.sensitive && !checked) return;
                        setIncludeSensitive(checked);
                      }}
                    />
                    <span>{t("Include clinical adult evaluations")}</span>
                  </label>
                )}
              </div>
            </details>
          </div>

          <footer className="comparison-planner__footer">
            <p>
              {t("Same effective prompt and settings within every pair.")}
            </p>
            <button
              type="button"
              className="button button--primary"
              disabled={!canSubmit || submitting}
              onClick={() => void submit()}
            >
              {submitting ? (
                <LoaderCircle className="spin" size={16} aria-hidden="true" />
              ) : (
                <Play size={16} aria-hidden="true" />
              )}
              {submitting ? t("Queuing…") : t("Queue comparison")}
            </button>
          </footer>
        </section>

        <section className="comparison-history" aria-labelledby="comparison-history-title">
          <header>
            <h2 id="comparison-history-title">{t("Recent runs")}</h2>
            <button
              type="button"
              className="icon-button"
              aria-label={t("Refresh comparisons")}
              disabled={refreshing}
              onClick={() => void refreshIndex()}
            >
              <RefreshCw
                className={refreshing ? "spin" : undefined}
                size={15}
                aria-hidden="true"
              />
            </button>
          </header>
          {runs.length ? (
            <div className="comparison-history__list">
              {runs.map((item) => (
                <button
                  type="button"
                  className={item.id === selectedRunId ? "is-active" : ""}
                  aria-current={item.id === selectedRunId ? "true" : undefined}
                  onClick={() => {
                    setRun(null);
                    setSelectedRunId(item.id);
                  }}
                  key={item.id}
                >
                  <span>
                    <strong>{item.name}</strong>
                    <small>
                      {formatRunDate(item.created_at, locale)}
                      {" · "}
                      {item.progress.completed}/{item.progress.total}
                    </small>
                  </span>
                  <i data-state={item.progress.state}>
                    {stateLabel(item.progress.state, t)}
                  </i>
                </button>
              ))}
            </div>
          ) : (
            <p className="comparison-history__empty">{t("No comparisons yet.")}</p>
          )}
        </section>
      </aside>

      <section className="comparison__results">
        {loading ? (
          <div className="comparison-empty">
            <LoaderCircle className="spin" size={22} aria-hidden="true" />
            <p>{t("Loading comparisons…")}</p>
          </div>
        ) : loadError && !run ? (
          <div className="comparison-empty comparison-empty--error">
            <CircleAlert size={22} aria-hidden="true" />
            <h2>{t("Comparisons are unavailable")}</h2>
            <p>{loadError}</p>
            <button
              type="button"
              className="button button--secondary button--small"
              onClick={() => void refreshIndex()}
            >
              {t("Try again")}
            </button>
          </div>
        ) : !run ? (
          <div className="comparison-empty">
            <span className="comparison-empty__icon" aria-hidden="true">
              <GitCompareArrows size={24} />
            </span>
            <h2>{t("A controlled comparison starts here")}</h2>
            <p>
              {t("Choose one target. The service builds a profile-driven evaluation plan.")}
            </p>
          </div>
        ) : (
          <ResultGrid run={run} />
        )}
      </section>
    </div>
  );
}
