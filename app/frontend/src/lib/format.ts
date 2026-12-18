const dateFormatters = new Map<string, Intl.DateTimeFormat>();
const relativeFormatters = new Map<string, Intl.RelativeTimeFormat>();
const RELATIVE_RANGES: Array<[number, Intl.RelativeTimeFormatUnit]> = [
  [60, "second"], [60, "minute"], [24, "hour"], [7, "day"],
  [4.345, "week"], [12, "month"], [Number.POSITIVE_INFINITY, "year"],
];

export function formatDate(
  value: string | null | undefined,
  options: Intl.DateTimeFormatOptions = {},
  locale?: string,
): string {
  if (!value) {
    return "—";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "—";
  }
  const settings: Intl.DateTimeFormatOptions = {
    dateStyle: "medium",
    timeStyle: "short",
    ...options,
  };
  const key = `${locale ?? ""}:${JSON.stringify(
    Object.entries(settings).sort(([a], [b]) => a.localeCompare(b)),
  )}`;
  let formatter = dateFormatters.get(key);
  if (!formatter) {
    formatter = new Intl.DateTimeFormat(locale, settings);
    if (dateFormatters.size >= 32) dateFormatters.delete(dateFormatters.keys().next().value!);
    dateFormatters.set(key, formatter);
  }
  return formatter.format(date);
}

export function formatRelativeTime(value: string, locale?: string): string {
  const date = new Date(value);
  const deltaSeconds = Math.round((date.getTime() - Date.now()) / 1_000);
  if (!Number.isFinite(deltaSeconds)) {
    return translate(
      locale?.toLowerCase().startsWith("zh") ? "zh-CN" : "en-US",
      "Unknown time",
    );
  }

  const key = locale ?? "";
  let formatter = relativeFormatters.get(key);
  if (!formatter) {
    formatter = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
    relativeFormatters.set(key, formatter);
  }
  let amount = deltaSeconds;
  for (const [divisor, unit] of RELATIVE_RANGES) {
    if (Math.abs(amount) < divisor) {
      return formatter.format(Math.round(amount), unit);
    }
    amount /= divisor;
  }
  return formatter.format(Math.round(amount), "year");
}

export function formatDuration(seconds: number, locale?: string): string {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return "—";
  }
  if (seconds < 60) {
    return locale?.toLowerCase().startsWith("zh")
      ? `${Math.floor(seconds)}秒`
      : `${Math.floor(seconds)}s`;
  }
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) {
    return locale?.toLowerCase().startsWith("zh")
      ? `${minutes}分 ${Math.floor(seconds % 60)}秒`
      : `${minutes}m ${Math.floor(seconds % 60)}s`;
  }
  const hours = Math.floor(minutes / 60);
  return locale?.toLowerCase().startsWith("zh")
    ? `${hours}时 ${minutes % 60}分`
    : `${hours}h ${minutes % 60}m`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return "—";
  }
  if (bytes < 1_024) {
    return `${bytes} B`;
  }
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1_024;
  let unit = units[0];
  for (let index = 1; index < units.length && value >= 1_024; index += 1) {
    value /= 1_024;
    unit = units[index];
  }
  return `${value >= 10 ? value.toFixed(0) : value.toFixed(1)} ${unit}`;
}

export function fileName(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).at(-1) ?? path;
}

export function formatSeed(seed: number | string | bigint): string {
  return typeof seed === "number" ? seed.toLocaleString("en-US") : String(seed);
}

export function sentenceCase(value: string): string {
  return value
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}
import { translate } from "../i18n";
