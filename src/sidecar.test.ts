import { beforeEach, describe, expect, it, vi } from "vitest";

const shell = vi.hoisted(() => ({
  sidecar: vi.fn(),
}));

vi.mock("@tauri-apps/plugin-shell", () => ({
  Command: { sidecar: shell.sidecar },
}));

import { killAllSidecars, spawnSidecar } from "./sidecar";

function createCommand() {
  const handlers = new Map<string, (payload: never) => void>();
  const child = {
    kill: vi.fn().mockResolvedValue(undefined),
    write: vi.fn().mockResolvedValue(undefined),
  };
  const command = {
    stdout: { on: vi.fn() },
    stderr: { on: vi.fn() },
    on: vi.fn((event: string, handler: (payload: never) => void) => handlers.set(event, handler)),
    spawn: vi.fn().mockResolvedValue(child),
  };
  shell.sidecar.mockReturnValue(command);
  return { child, handlers };
}

describe("sidecar lifecycle", () => {
  beforeEach(async () => {
    await killAllSidecars();
    vi.clearAllMocks();
  });

  it("kills a running sidecar during application shutdown", async () => {
    const { child } = createCommand();

    await spawnSidecar("list-models");
    await killAllSidecars();

    expect(child.kill).toHaveBeenCalledOnce();
  });

  it("does not kill a sidecar that has already exited", async () => {
    const { child, handlers } = createCommand();
    const running = await spawnSidecar("list-models");

    handlers.get("close")?.({ code: 0 } as never);
    await running.completion;
    await killAllSidecars();

    expect(child.kill).not.toHaveBeenCalled();
  });
});
