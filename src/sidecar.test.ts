import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const shell = vi.hoisted(() => ({
  sidecar: vi.fn(),
}));

vi.mock("@tauri-apps/plugin-shell", () => ({
  Command: { sidecar: shell.sidecar },
}));

import { spawnSidecar, stopAllSidecars, stopSidecar } from "./sidecar";

const CANCEL_LINE = '{"type":"cancel"}\n';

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
  const close = () => handlers.get("close")?.({ code: 0 } as never);
  return { child, close };
}

describe("sidecar lifecycle", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.useFakeTimers();
  });

  afterEach(async () => {
    // Expire any sidecar a test left running so the next test starts clean.
    const pending = stopAllSidecars();
    await vi.runAllTimersAsync();
    await pending;
    vi.useRealTimers();
  });

  it("asks a running sidecar to cancel when the application closes", async () => {
    const { child, close } = createCommand();
    await spawnSidecar("list-models");

    const stopping = stopAllSidecars();
    await vi.advanceTimersByTimeAsync(0);
    close();
    await stopping;

    expect(child.write).toHaveBeenCalledWith(CANCEL_LINE);
  });

  it("does nothing to a sidecar that has already exited", async () => {
    const { child, close } = createCommand();
    const running = await spawnSidecar("list-models");
    child.write.mockClear();

    close();
    await running.completion;
    await stopAllSidecars();

    expect(child.write).not.toHaveBeenCalled();
    expect(child.kill).not.toHaveBeenCalled();
  });

  it("does not kill a sidecar that closes within the deadline", async () => {
    const { child, close } = createCommand();
    const running = await spawnSidecar("list-models");
    child.write.mockClear();

    const stopping = stopSidecar(running.child, 1000);
    await vi.advanceTimersByTimeAsync(0);
    close();
    await stopping;
    await vi.advanceTimersByTimeAsync(5000);

    expect(child.write).toHaveBeenCalledWith(CANCEL_LINE);
    expect(child.kill).not.toHaveBeenCalled();
  });

  it("kills a sidecar that does not close within the deadline", async () => {
    const { child } = createCommand();
    const running = await spawnSidecar("list-models");

    const stopping = stopSidecar(running.child, 1000);
    await vi.advanceTimersByTimeAsync(999);
    expect(child.kill).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    await stopping;

    expect(child.kill).toHaveBeenCalledOnce();
  });
});
