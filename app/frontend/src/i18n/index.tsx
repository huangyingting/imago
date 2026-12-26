import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useLayoutEffect,
  useMemo,
  useState,
} from "react";
import { readStored, writeStored } from "../lib/storage";
import { STORAGE_KEYS } from "../lib/storageKeys";

export const LOCALES = ["zh-CN", "en-US"] as const;
export type Locale = (typeof LOCALES)[number];

import { EN_US, type MessageKey } from "./en-US";
import { ZH_CN } from "./zh-CN";

export type { MessageKey };
export type TranslationParams = Record<string, string | number>;
export type Translate = (
  key: MessageKey,
  params?: TranslationParams,
) => string;


const MESSAGES: Record<Locale, Record<MessageKey, string>> = {
  "zh-CN": ZH_CN,
  "en-US": EN_US,
};

export const LOCALE_STORAGE_KEY = STORAGE_KEYS.locale;

function isLocale(value: string | null): value is Locale {
  return LOCALES.includes(value as Locale);
}

function preferredLocale(): Locale {
  if (typeof window !== "undefined") {
    const stored = readStored(LOCALE_STORAGE_KEY);
    if (isLocale(stored)) {
      return stored;
    }
  }
  return "zh-CN";
}

export function isMessageKey(key: string): key is MessageKey {
  return Object.hasOwn(EN_US, key);
}

/** Translations the models publish for their own labels and hints, by
 * locale then English text; registered when the Studio loads its defaults. */
const SERVICE_TEXT = new Map<string, Map<string, string>>();

export function registerServiceTranslations(
  translations: Record<string, Record<string, string>>,
): void {
  for (const [locale, text] of Object.entries(translations)) {
    const table = SERVICE_TEXT.get(locale) ?? new Map<string, string>();
    for (const [english, translated] of Object.entries(text)) table.set(english, translated);
    SERVICE_TEXT.set(locale, table);
  }
}

/** ``text`` as a model translates it into ``locale``, if it does. */
export function serviceText(locale: Locale, text: string): string | undefined {
  return SERVICE_TEXT.get(locale)?.get(text);
}

/** A label the service publishes, translated when a model or the catalog has it. */
export function serviceLabel(label: string, locale: Locale, t: Translate): string {
  return serviceText(locale, label) ?? (isMessageKey(label) ? t(label) : label);
}

/** A model workflow's ID as a translated label. */
export function workflowLabel(id: string, locale: Locale, t: Translate): string {
  return serviceLabel(id.charAt(0).toUpperCase() + id.slice(1), locale, t);
}

export function translate(
  locale: Locale,
  key: MessageKey,
  params: TranslationParams = {},
): string {
  return Object.entries(params).reduce(
    (message, [name, value]) =>
      message.replaceAll(`{${name}}`, String(value)),
    MESSAGES[locale][key],
  );
}

interface I18nValue {
  locale: Locale;
  setLocale: (locale: Locale) => void;
  t: Translate;
}

const DEFAULT_VALUE: I18nValue = {
  locale: "en-US",
  setLocale: () => {},
  t: (key, params) => translate("en-US", key, params),
};

const I18nContext = createContext<I18nValue>(DEFAULT_VALUE);

interface I18nProviderProps {
  children: ReactNode;
  /** Test/embed override that bypasses a stored production preference. */
  initialLocale?: Locale;
  persist?: boolean;
}

export function I18nProvider({
  children,
  initialLocale,
  persist = true,
}: I18nProviderProps) {
  const [locale, setLocaleState] = useState<Locale>(
    () => initialLocale ?? preferredLocale(),
  );

  useLayoutEffect(() => {
    document.documentElement.lang = locale;
  }, [locale]);

  const setLocale = useCallback(
    (next: Locale) => {
      setLocaleState(next);
      document.documentElement.lang = next;
      if (!persist) {
        return;
      }
      writeStored(LOCALE_STORAGE_KEY, next);
    },
    [persist],
  );

  const t = useCallback<Translate>(
    (key, params) => translate(locale, key, params),
    [locale],
  );
  const value = useMemo(
    () => ({ locale, setLocale, t }),
    [locale, setLocale, t],
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nValue {
  return useContext(I18nContext);
}
