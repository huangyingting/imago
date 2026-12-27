import { afterEach, describe, expect, it, vi } from "vitest";

import { AccountModal } from "../../src/components/AccountModal";
import { SignInView } from "../../src/components/SignInView";
import { api } from "../../src/lib/api";
import type { AuthMeResponse } from "../../src/types/api";
import { overlay, render } from "../harness";

async function flush(harness: { act: (fn: () => Promise<void> | void) => Promise<void> }) {
  for (let step = 0; step < 4; step += 1) {
    await harness.act(async () => {
      await Promise.resolve();
    });
  }
}

function findButton(root: ParentNode, text: string): HTMLButtonElement | undefined {
  return [...root.querySelectorAll<HTMLButtonElement>("button")].find(
    (candidate) => candidate.textContent?.trim() === text,
  );
}

afterEach(() => {
  vi.restoreAllMocks();
  document.body.innerHTML = "";
  window.history.replaceState(null, "", "/");
});

const PROVIDERS = [
  { id: "google", display_name: "Google", kind: "oidc" as const },
  { id: "github", display_name: "GitHub", kind: "github" as const },
];

describe("SignInView", () => {
  it("requires a setup code during first-time setup and includes it in the login URL", async () => {
    const auth: AuthMeResponse = {
      auth_enabled: true,
      authenticated: false,
      needs_setup: true,
      registration_mode: "invite",
      providers: PROVIDERS,
      scopes: [],
      user: null,
    };
    const navigated: string[] = [];
    const harness = render(
      <SignInView auth={auth} onNavigateUrl={(url) => navigated.push(url)} />,
    );

    expect(harness.container.textContent).toContain("First-time setup");
    const googleBtn = findButton(harness.container, "Continue with Google")!;
    expect(googleBtn.disabled).toBe(true);

    const input = harness.container.querySelector<HTMLInputElement>("input")!;
    await harness.act(() => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
      setter.call(input, "SETUP-CODE-123");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(googleBtn.disabled).toBe(false);
    await harness.act(() => googleBtn.click());
    expect(navigated).toEqual(["/v1/auth/login/google?setup_code=SETUP-CODE-123"]);
    harness.unmount();
  });

  it("displays auth_error notices and forwards invite codes from the query string", async () => {
    window.history.replaceState(
      null,
      "",
      "/?invite=INV-999&auth_error=registration_closed",
    );
    const auth: AuthMeResponse = {
      auth_enabled: true,
      authenticated: false,
      needs_setup: false,
      registration_mode: "invite",
      providers: PROVIDERS,
      scopes: [],
      user: null,
    };
    const navigated: string[] = [];
    const harness = render(
      <SignInView auth={auth} onNavigateUrl={(url) => navigated.push(url)} />,
    );

    expect(harness.container.textContent).toContain(
      "Sign-up is invite only. Ask an administrator for an invitation link.",
    );
    const githubBtn = findButton(harness.container, "Continue with GitHub")!;
    await harness.act(() => githubBtn.click());
    expect(navigated).toEqual(["/v1/auth/login/github?invite=INV-999"]);
    harness.unmount();
  });
});

describe("AccountModal", () => {
  it("supports identity linking, admin invitations, and registration mode updates", async () => {
    const auth: AuthMeResponse = {
      auth_enabled: true,
      authenticated: true,
      auth_kind: "session",
      needs_setup: false,
      registration_mode: "invite",
      providers: PROVIDERS,
      scopes: ["read", "generate", "manage", "admin"],
      user: {
        id: "user-admin",
        display_name: "Alice Admin",
        email: "alice@example.com",
        role: "admin",
        workspace_id: "default",
      },
    };
    vi.spyOn(api, "authIdentities").mockResolvedValue({
      identities: [
        {
          id: "ident-1",
          provider_id: "google",
          issuer: "https://idp.example.test",
          subject: "sub-1",
          email: "alice@example.com",
          display_name: "Alice",
        },
      ],
    });
    const startLink = vi
      .spyOn(api, "startIdentityLink")
      .mockResolvedValue({ authorize_url: "https://github.com/login/oauth/authorize?state=abc" });
    vi.spyOn(api, "adminInvitations").mockResolvedValue({ invitations: [] });
    const createInvite = vi.spyOn(api, "createAdminInvitation").mockResolvedValue({
      invitation: {
        id: "inv-1",
        email: "bob@example.com",
        role: "member",
        status: "pending",
        expires_at: "2027-01-03T00:00:00+00:00",
      },
      token: "tok-1",
      invite_url: "https://imago.example.test/?invite=tok-1",
    });
    vi.spyOn(api, "adminSettings").mockResolvedValue({
      settings: {
        registration_mode: "invite",
        public_origin: "https://imago.example.test",
        session_idle_days: 7,
        session_max_days: 30,
        providers: PROVIDERS,
      },
    });
    const updateSettings = vi.spyOn(api, "updateAdminSettings").mockResolvedValue({
      settings: {
        registration_mode: "open",
        public_origin: "https://imago.example.test",
        session_idle_days: 7,
        session_max_days: 30,
        providers: PROVIDERS,
      },
    });

    const navigated: string[] = [];
    const harness = render(
      <AccountModal
        open
        auth={auth}
        onClose={() => {}}
        onSignedOut={() => {}}
        onNavigateUrl={(url) => navigated.push(url)}
      />,
    );
    await flush(harness);

    expect(overlay().textContent).toContain("Alice Admin");
    expect(findButton(overlay(), "Unlink")?.disabled).toBe(true);
    await harness.act(async () => {
      findButton(overlay(), "Link GitHub")?.click();
    });
    await flush(harness);
    expect(startLink).toHaveBeenCalledWith("github");
    expect(navigated).toEqual(["https://github.com/login/oauth/authorize?state=abc"]);

    await harness.act(async () => {
      findButton(overlay(), "Invitations")?.click();
    });
    await flush(harness);
    await harness.act(async () => {
      findButton(overlay(), "Create invitation")?.click();
    });
    await flush(harness);
    expect(createInvite).toHaveBeenCalledWith({
      email: null,
      role: "member",
      expires_in_days: 7,
    });
    expect(overlay().textContent).toContain("https://imago.example.test/?invite=tok-1");

    await harness.act(async () => {
      findButton(overlay(), "Settings")?.click();
    });
    await flush(harness);
    await harness.act(async () => {
      findButton(overlay(), "Open sign-up")?.click();
    });
    await flush(harness);
    expect(updateSettings).toHaveBeenCalledWith("open");
    harness.unmount();
  });
});
