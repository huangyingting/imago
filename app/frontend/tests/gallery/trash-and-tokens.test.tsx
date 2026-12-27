import { afterEach, describe, expect, it, vi } from "vitest";

import { AccessTokensModal } from "../../src/components/AccessTokensModal";
import { TrashDialog } from "../../src/features/gallery/components/TrashDialog";
import type { NotificationInput } from "../../src/hooks/useNotifications";
import { api } from "../../src/lib/api";
import type { TrashEntry } from "../../src/types/api";
import { overlay, render } from "../harness";

function entry(id: string, path: string): TrashEntry {
  return {
    id: `source-1700000000000000000-${id.padEnd(32, "0")}`,
    image_id: id.padEnd(32, "0"),
    origin: "source",
    path,
    size: 2048,
    favorite: false,
    deleted_at: "2026-12-25T10:00:00+00:00",
    expires_at: "2027-01-24T10:00:00+00:00",
    urls: { thumbnail: `/v1/trash/${id}/thumbnail` },
  };
}

function button(label: string): HTMLButtonElement | undefined {
  return [...overlay().querySelectorAll<HTMLButtonElement>("button")].find(
    (candidate) => candidate.textContent?.trim() === label,
  );
}

async function flush(harness: { act: (fn: () => Promise<void> | void) => Promise<void> }) {
  for (let step = 0; step < 4; step += 1) {
    await harness.act(async () => {
      await Promise.resolve();
    });
  }
}

afterEach(() => {
  vi.restoreAllMocks();
  document.body.innerHTML = "";
});

describe("TrashDialog", () => {
  it("restores the selected images and reports conflicts", async () => {
    const entries = [entry("a", "day/a.png"), entry("b", "b.png")];
    vi.spyOn(api, "trash").mockResolvedValue({ entries, total: 2, bytes: 4096, retention_days: 30 });
    const restore = vi.spyOn(api, "restoreTrash").mockResolvedValue({
      restored: [entries[0].image_id],
      missing: [],
      conflicts: [entries[1].id],
    });
    const notes: NotificationInput[] = [];
    const restored = vi.fn();
    const harness = render(
      <TrashDialog onClose={() => {}} onRestored={restored} onNotify={(note) => notes.push(note)} />,
    );
    await flush(harness);

    expect(overlay().textContent).toContain("Deleted images stay here for 30 days");
    expect(overlay().querySelectorAll(".trash-card")).toHaveLength(2);
    expect(button("Restore")?.disabled).toBe(true);

    await harness.act(() => button("Select all")?.click());
    await harness.act(async () => {
      button("Restore 2")?.click();
    });
    await flush(harness);

    expect(restore).toHaveBeenCalledWith(entries.map((item) => item.id));
    expect(restored).toHaveBeenCalledTimes(1);
    expect(notes.map((note) => note.title)).toEqual([
      "Restored 1 to the gallery.",
      "1 not restored: another file now has the same name.",
    ]);
    harness.unmount();
  });

  it("asks before deleting forever", async () => {
    const entries = [entry("a", "a.png")];
    vi.spyOn(api, "trash").mockResolvedValue({ entries, total: 1, bytes: 2048, retention_days: 30 });
    const purge = vi.spyOn(api, "purgeTrash").mockResolvedValue({ purged: [entries[0].id], missing: [] });
    const harness = render(<TrashDialog onClose={() => {}} onRestored={() => {}} onNotify={() => {}} />);
    await flush(harness);

    await harness.act(() => (overlay().querySelector(".trash-card") as HTMLButtonElement).click());
    await harness.act(() => button("Delete forever")?.click());
    expect(purge).not.toHaveBeenCalled();
    expect(overlay().textContent).toContain("Delete 1 forever?");
    await harness.act(async () => {
      button("Delete forever")?.click();
    });
    await flush(harness);
    expect(purge).toHaveBeenCalledWith([entries[0].id]);
    harness.unmount();
  });
});

describe("AccessTokensModal", () => {
  it("creates a token, shows its secret once and revokes tokens", async () => {
    const token = {
      id: "0123456789ab",
      name: "nightly",
      scopes: ["manage" as const],
      workspace_id: "default",
      created_at: "2026-12-26T00:00:00+00:00",
      expires_at: "2027-03-26T00:00:00+00:00",
      last_used_at: null,
    };
    const list = vi
      .spyOn(api, "accessTokens")
      .mockResolvedValueOnce({ tokens: [] })
      .mockResolvedValue({ tokens: [token] });
    const create = vi
      .spyOn(api, "createAccessToken")
      .mockResolvedValue({ token, secret: "imago_pat_0123456789ab_secret" });
    const revoke = vi.spyOn(api, "revokeAccessToken").mockResolvedValue();
    const harness = render(<AccessTokensModal open onClose={() => {}} />);
    await flush(harness);
    expect(overlay().textContent).toContain("No access tokens yet.");

    const input = overlay().querySelector<HTMLInputElement>(".access-tokens__form input")!;
    await harness.act(() => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
      setter.call(input, "nightly");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await harness.act(async () => {
      button("Create token")?.click();
    });
    await flush(harness);

    expect(create).toHaveBeenCalledWith("nightly", ["manage"], 90);
    expect(overlay().querySelector(".access-tokens__secret code")?.textContent).toBe(
      "imago_pat_0123456789ab_secret",
    );
    expect(list).toHaveBeenCalledTimes(2);
    expect(overlay().textContent).toContain("Never used");

    await harness.act(() => button("Revoke")?.click());
    await harness.act(async () => {
      button("Revoke")?.click();
    });
    await flush(harness);
    expect(revoke).toHaveBeenCalledWith("0123456789ab");
    harness.unmount();
  });

  it("hides the admin scope option for member accounts", async () => {
    vi.spyOn(api, "accessTokens").mockResolvedValue({ tokens: [] });
    const harness = render(
      <AccessTokensModal open onClose={() => {}} userRole="member" />,
    );
    await flush(harness);
    expect(overlay().textContent).toContain("Generate images");
    expect(overlay().textContent).not.toContain("Admin");
    harness.unmount();
  });
});
