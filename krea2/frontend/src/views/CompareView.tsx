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
  ComparisonPrompt,
  ComparisonRun,
  ComparisonRunState,
  ComparisonRunSummary,
  ComparisonSamplingProfile,
  ComparisonSuite,
  Sampler,
  Scheduler,
} from "../types/api";

const ACTIVE_POLL_MS = 2_500;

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

function promptMeta(
  prompt: ComparisonPrompt,
  t: ReturnType<typeof useI18n>["t"],
): string {
  const people = {
    one: t("one person"),
    two: t("two people"),
    group: t("group"),
  }[prompt.people];
  const framing = {
    headshot: t("headshot"),
    "half-body": t("half-body"),
    "full-body": t("full-body"),
  }[prompt.framing];
  const era = {
    ancient: t("ancient"),
    "early-modern": t("early-modern"),
    contemporary: t("contemporary"),
  }[prompt.era];
  return `${prompt.language.toUpperCase()} · ${people} · ${framing} · ${era}`;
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

export function CompareView({ onNotify }: CompareViewProps) {
  const { locale, t } = useI18n();
  const [options, setOptions] = useState<ComparisonOptions | null>(null);
  const [runs, setRuns] = useState<ComparisonRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [run, setRun] = useState<ComparisonRun | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [kind, setKind] = useState<ComparisonKind>("lora");
  const [baseModel, setBaseModel] = useState("");
  const [targetModel, setTargetModel] = useState("");
  const [targetLora, setTargetLora] = useState("");
  const [suite, setSuite] = useState<ComparisonSuite>("quick");
  const [samplingProfile, setSamplingProfile] =
    useState<ComparisonSamplingProfile>("fixed");
  const [sampler, setSampler] = useState<Sampler>("euler");
  const [scheduler, setScheduler] = useState<Scheduler>("beta");
  const [size, setSize] = useState<1024 | 2048>(1024);
  const [steps, setSteps] = useState(8);
  const [includeSensitive, setIncludeSensitive] = useState(false);
  const [customStrength, setCustomStrength] = useState(false);
  const [strength, setStrength] = useState(1);
  const [promptIds, setPromptIds] = useState<string[]>([]);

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
        if (controller.signal.aborted) return;
        setLoadError(errorMessage(error, locale));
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
        : (options.loras.find((target) => !target.sensitive)?.id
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
  const visiblePrompts = useMemo(
    () => options?.prompts.filter(
      (prompt) => includeSensitive || !prompt.sensitive,
    ) ?? [],
    [includeSensitive, options],
  );

  const selectTargetLora = (value: string) => {
    setTargetLora(value);
    const target = options?.loras.find((item) => item.id === value);
    if (target?.sensitive) setIncludeSensitive(true);
    if (target) setStrength(target.default_strength);
  };

  const togglePrompt = (promptId: string) => {
    setPromptIds((current) =>
      current.includes(promptId)
        ? current.filter((id) => id !== promptId)
        : [...current, promptId],
    );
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
      !options
      || !baseModel
      || (kind === "model" ? !targetModel : !targetLora)
    ) {
      return;
    }
    setSubmitting(true);
    try {
      const response = await api.createComparison({
        kind,
        base_model: baseModel,
        ...(kind === "model"
          ? { target_model: targetModel }
          : {
              target_lora: targetLora,
              ...(customStrength ? { strengths: [strength] } : {}),
            }),
        suite,
        sampling_profile: samplingProfile,
        sampler,
        scheduler,
        width: size,
        height: size,
        steps,
        include_sensitive: includeSensitive,
        ...(promptIds.length ? { prompt_ids: promptIds } : {}),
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

  const canSubmit = Boolean(
    options
    && baseModel
    && (kind === "model" ? targetModel : targetLora)
    && Number.isInteger(steps)
    && steps >= 1
    && steps <= 100
    && (
      kind === "model"
      || !selectedTarget?.sensitive
      || includeSensitive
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
                    onClick={() => setKind(value)}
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
                    hint: `${categoryLabel(target.category, t)} · ${target.collection_label}`,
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
                {(["quick", "standard"] as ComparisonSuite[]).map((value) => (
                  <button
                    type="button"
                    className={`segmented__option ${suite === value ? "is-active" : ""}`}
                    aria-pressed={suite === value}
                    onClick={() => setSuite(value)}
                    key={value}
                  >
                    {value === "quick" ? t("Quick") : t("Standard")}
                    <small>{value === "quick" ? "4" : "8"}</small>
                  </button>
                ))}
              </div>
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
                    onChange={(value) =>
                      setSamplingProfile(value as ComparisonSamplingProfile)
                    }
                    options={[
                      { value: "fixed", label: t("Fixed pair") },
                      { value: "varied", label: t("Four varied pairs") },
                    ]}
                  />
                </div>
                {samplingProfile === "fixed" && (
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
                )}
                <div className="comparison-advanced__pair">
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
                    {!customStrength && (
                      <p className="field__hint">
                        {selectedTarget.category.endsWith("control")
                          ? t("Uses the published low and high strengths.")
                          : t("Uses the published default strength {strength}.", {
                              strength: selectedTarget.default_strength,
                            })}
                      </p>
                    )}
                  </div>
                )}
                <label className="field__switch">
                  <input
                    type="checkbox"
                    checked={includeSensitive}
                    onChange={(event) => {
                      const checked = event.target.checked;
                      if (selectedTarget?.sensitive && !checked) return;
                      setIncludeSensitive(checked);
                      if (!checked) {
                        setPromptIds((current) => current.filter((id) =>
                          !options?.prompts.find((prompt) => prompt.id === id)?.sensitive
                        ));
                      }
                    }}
                  />
                  <span>{t("Include clinical adult evaluations")}</span>
                </label>
                <details className="comparison-prompts">
                  <summary>
                    {t("Prompt templates")}
                    <span>
                      {promptIds.length
                        ? t("{count} selected", { count: promptIds.length })
                        : t("Automatic")}
                    </span>
                  </summary>
                  <div className="comparison-prompts__list">
                    {visiblePrompts.map((prompt) => (
                      <label key={prompt.id}>
                        <input
                          type="checkbox"
                          checked={promptIds.includes(prompt.id)}
                          onChange={() => togglePrompt(prompt.id)}
                        />
                        <span>
                          <strong>{promptLabel(prompt, locale)}</strong>
                          <small>{promptMeta(prompt, t)}</small>
                        </span>
                      </label>
                    ))}
                  </div>
                  {promptIds.length > 0 && (
                    <button
                      type="button"
                      className="text-button"
                      onClick={() => setPromptIds([])}
                    >
                      {t("Use automatic suite")}
                    </button>
                  )}
                </details>
              </div>
            </details>
          </div>

          <footer className="comparison-planner__footer">
            <p>
              {t("Same seed and settings within every pair. WebP results are kept locally.")}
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
                      {formatRunDate(item.created_at, locale)} · {item.progress.completed}/{item.progress.total}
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
              {t("Choose one target. The service prepares paired prompts and keeps every other variable fixed.")}
            </p>
          </div>
        ) : (
          <>
            <header className="comparison-results__head">
              <div>
                <p className="eyebrow">
                  {categoryLabel(run.category, t)} · {run.suite === "quick" ? t("Quick") : t("Standard")}
                </p>
                <h2>{run.name}</h2>
                <p>
                  {run.width}×{run.height} · {run.steps} {t("steps")} · {run.sampling_profile === "varied" ? t("Four varied pairs") : t("Fixed pair")}
                </p>
              </div>
              <div
                className="comparison-progress"
                data-state={run.progress.state}
                role="status"
              >
                <strong>{run.progress.completed}/{run.progress.total}</strong>
                <span>{stateLabel(run.progress.state, t)}</span>
              </div>
            </header>

            <div className="comparison-results__cases">
              {run.cases.map((item, index) => (
                <section className="comparison-case" key={item.id}>
                  <header className="comparison-case__head">
                    <span>{String(index + 1).padStart(2, "0")}</span>
                    <div>
                      <h3>{promptLabel(item.prompt, locale)}</h3>
                      <p>
                        {promptMeta(item.prompt, t)}
                      </p>
                    </div>
                    <code>
                      {item.sampler} / {item.scheduler} · {t("seed {seed}", { seed: item.seed })}
                    </code>
                  </header>
                  <details className="comparison-case__prompt">
                    <summary>{t("View prompt")}</summary>
                    <p lang={item.prompt.language === "zh" ? "zh-CN" : "en"}>
                      {item.prompt.prompt}
                    </p>
                  </details>
                  <div
                    className="comparison-case__variants"
                    data-variants={item.variants.length}
                  >
                    {item.variants.map((variant) => (
                      <article className="comparison-variant" key={variant.id}>
                        <header>
                          <div>
                            <strong>{variant.label}</strong>
                            <small>{variant.model}</small>
                          </div>
                          <span data-state={variant.state}>
                            {stateLabel(variant.state, t)}
                          </span>
                        </header>
                        {variant.image ? (
                          <a
                            className="comparison-variant__image"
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
                            className="comparison-variant__pending"
                            data-state={variant.state}
                          >
                            {variant.state === "failed" || variant.state === "missing" ? (
                              <CircleAlert size={22} aria-hidden="true" />
                            ) : variant.state === "running" ? (
                              <LoaderCircle className="spin" size={22} aria-hidden="true" />
                            ) : (
                              <ImageIcon size={22} aria-hidden="true" />
                            )}
                            <span>
                              {variant.job?.error
                                || (variant.state === "queued"
                                  ? t("Waiting for a slot")
                                  : stateLabel(variant.state, t))}
                            </span>
                          </div>
                        )}
                      </article>
                    ))}
                  </div>
                </section>
              ))}
            </div>
          </>
        )}
      </section>
    </div>
  );
}
