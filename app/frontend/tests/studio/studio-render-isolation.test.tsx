import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useStudioStatus } from "../../src/features/studio/domain/studioStatus";
import { api } from "../../src/lib/api";
import type { Job, ServiceStatus } from "../../src/types/api";
import { CreateView } from "../../src/views/CreateView";
import {
  GENERATION_DEFAULTS,
  composerOptions,
  withPublishedWorkflows,
} from "../backendFixtures";
import { render } from "../harness";

const workbench = vi.hoisted(() => ({ renders: 0 }));

vi.mock("../../src/features/studio/components/StudioWorkbench", async (importActual) => {
  const actual = await importActual<
    typeof import("../../src/features/studio/components/StudioWorkbench")
  >();
  return {
    StudioWorkbench(props: Parameters<typeof actual.StudioWorkbench>[0]) {
      workbench.renders += 1;
      return <actual.StudioWorkbench {...props} />;
    },
  };
});

function serviceStatus(overrides: Partial<ServiceStatus> = {}): ServiceStatus {
  return {
    instance_id: "instance",
    mode: "service",
    state: "running",
    ready: true,
    uptime_seconds: 1,
    stage: "sampling",
    current: { source: "submitted", job_id: "a" },
    queue: null,
    last_error: null,
    last_outputs: [],
    eta_seconds: 12,
    ...overrides,
  };
}

const noop = () => {};
const accepted: Job[] = [];
let setHostStatus: (status: ServiceStatus) => void = noop;
let setHostTick: (tick: number) => void = noop;

/** Mirrors App: unrelated state changes re-render the host on every event. */
function Host() {
  const [status, setStatus] = useState(serviceStatus);
  const [tick, setTick] = useState(0);
  setHostStatus = setStatus;
  setHostTick = setTick;
  const studioStatus = useStudioStatus(status);
  return (
    <div data-tick={tick}>
      <CreateView
        status={studioStatus}
        acceptedJobs={accepted}
        onAccepted={noop}
        onNotify={noop}
      />
    </div>
  );
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Studio render isolation", () => {
  it("skips host renders and status ticks that change nothing it shows", async () => {
    vi.spyOn(api, "defaults").mockResolvedValue(
      withPublishedWorkflows({ ...GENERATION_DEFAULTS, options: composerOptions() }),
    );
    vi.spyOn(api, "recipes").mockResolvedValue({
      default_recipe_id: GENERATION_DEFAULTS.default_recipe_id,
      original_recipe_id: GENERATION_DEFAULTS.original_recipe_id,
      recipes: [],
      total: 0,
    });
    vi.spyOn(api, "identityReferences").mockResolvedValue({ references: [] });
    vi.spyOn(api, "images").mockResolvedValue({
      images: [], total: 0, next_cursor: null,
    } as unknown as Awaited<ReturnType<typeof api.images>>);
    const harness = render(<Host />);
    await harness.act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    const settled = workbench.renders;

    await harness.act(() => setHostTick(1));
    await harness.act(() =>
      setHostStatus(serviceStatus({ uptime_seconds: 2, current: { source: "submitted", job_id: "a" } })),
    );
    expect(workbench.renders).toBe(settled);

    await harness.act(() => setHostStatus(serviceStatus({ stage: "decoding" })));
    expect(workbench.renders).toBeGreaterThan(settled);
    harness.unmount();
  });
});
