import { afterEach, describe, expect, it, vi } from "vitest";

afterEach(() => vi.restoreAllMocks());

describe("cached date formatters", () => {
  it("shares formatters for equivalent options while respecting custom options", async () => {
    vi.resetModules();
    const DateFormatter = Intl.DateTimeFormat;
    const RelativeFormatter = Intl.RelativeTimeFormat;
    const dates = vi.spyOn(Intl, "DateTimeFormat").mockImplementation(function (...args) {
      return new DateFormatter(...args);
    });
    const relative = vi.spyOn(Intl, "RelativeTimeFormat").mockImplementation(function (...args) {
      return new RelativeFormatter(...args);
    });
    const { formatDate, formatRelativeTime } = await import("../../src/lib/format");
    const value = "2026-08-17T10:44:40Z";
    for (let i = 0; i < 20; i++) {
      formatDate(value);
      formatRelativeTime(value);
    }
    expect(dates).toHaveBeenCalledTimes(1);
    expect(relative).toHaveBeenCalledTimes(1);
    const custom = formatDate(value, { timeZone: "UTC", dateStyle: "full" });
    expect(formatDate(value, { dateStyle: "full", timeZone: "UTC" })).toBe(custom);
    expect(custom).not.toBe(formatDate(value));
    expect(dates).toHaveBeenCalledTimes(2);
    expect(formatDate(null)).toBe("—");
    expect(formatDate("invalid")).toBe("—");
    expect(formatRelativeTime("invalid")).toBe("Unknown time");
  });
});
