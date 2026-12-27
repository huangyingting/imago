import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { AppShell } from "../../src/components/AppShell";
import { LOCALE_STORAGE_KEY } from "../../src/i18n";
import { render } from "../harness";

function shell() {
  return (
    <AppShell view="studio" onNavigate={() => {}}>
      <p>workspace</p>
    </AppShell>
  );
}

beforeEach(() => {
  window.localStorage.clear();
  document.documentElement.lang = "";
});

afterEach(() => {
  window.localStorage.clear();
});

describe("shared-screen language selection", () => {
  it("uses Simplified Chinese when no preference exists", () => {
    const harness = render(shell(), { locale: null, persist: true });

    expect(document.documentElement.lang).toBe("zh-CN");
    expect(harness.container.querySelector(".topnav")?.textContent).toContain(
      "生成图像",
    );
    const toggle = harness.container.querySelector<HTMLButtonElement>(
      "button.language-switch",
    );
    expect(toggle?.getAttribute("aria-label")).toBe("切换语言: English");
    expect(toggle?.textContent).toBe("EN");
    expect(window.localStorage.getItem(LOCALE_STORAGE_KEY)).toBeNull();
    harness.unmount();
  });

  it("selects and persists English in-page", async () => {
    let harness = render(shell(), { locale: null, persist: true });

    await harness.act(() => {
      harness.container
        .querySelector<HTMLButtonElement>('button.language-switch[lang="en"]')
        ?.click();
    });

    expect(document.documentElement.lang).toBe("en-US");
    expect(window.localStorage.getItem(LOCALE_STORAGE_KEY)).toBe("en-US");
    expect(harness.container.querySelector(".topnav")?.textContent).toContain(
      "Gallery",
    );
    expect(
      harness.container.querySelector<HTMLButtonElement>("button.language-switch")
        ?.textContent,
    ).toBe("中");
    harness.unmount();

    harness = render(shell(), { locale: null, persist: true });
    expect(document.documentElement.lang).toBe("en-US");
    expect(harness.container.querySelector(".topnav")?.textContent).toContain(
      "Create",
    );
    harness.unmount();
  });
});
