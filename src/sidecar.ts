import { Command } from "@tauri-apps/plugin-shell";
import type { Child } from "@tauri-apps/plugin-shell";
import type { ModelState, PythonEvent } from "./types";

const SIDECAR = "binaries/wakeupmoji-python";
const STOP_TIMEOUT_MS = 15_000;
const CANCEL_LINE = `${JSON.stringify({ type: "cancel" })}\n`;
// Each value resolves once that process has closed or errored.
const activeChildren = new Map<Child, Promise<void>>();

export type RunningSidecar = {
  child: Child;
  completion: Promise<PythonEvent[]>;
};

export async function spawnSidecar(
  operation: string,
  request?: unknown,
  onEvent?: (event: PythonEvent) => void,
): Promise<RunningSidecar> {
  const command = Command.sidecar(SIDECAR, [operation]);
  const events: PythonEvent[] = [];
  let errorMessage = "";
  let child: Child | undefined;
  let finished = false;

  let resolveClosed!: () => void;
  const closed = new Promise<void>((resolve) => {
    resolveClosed = resolve;
  });

  const releaseChild = () => {
    finished = true;
    resolveClosed();
    if (child) activeChildren.delete(child);
  };

  command.stdout.on("data", (line) => {
    try {
      const event = JSON.parse(line) as PythonEvent;
      events.push(event);
      if (event.type === "error" && event.message) {
        errorMessage = event.message;
      }
      onEvent?.(event);
    } catch {
      onEvent?.({ type: "log", message: line });
    }
  });
  command.stderr.on("data", (line) => {
    errorMessage = line;
    onEvent?.({ type: "log", message: line });
  });

  let resolveCompletion!: (events: PythonEvent[]) => void;
  let rejectCompletion!: (error: Error) => void;
  const completion = new Promise<PythonEvent[]>((resolve, reject) => {
    resolveCompletion = resolve;
    rejectCompletion = reject;
  });
  command.on("close", ({ code }) => {
    releaseChild();
    if (code === 0) {
      resolveCompletion(events);
    } else {
      rejectCompletion(new Error(errorMessage || `Python sidecarが終了コード ${code} で停止しました。`));
    }
  });
  command.on("error", (error) => {
    releaseChild();
    rejectCompletion(new Error(error));
  });

  child = await command.spawn();
  if (!finished) activeChildren.set(child, closed);
  if (request !== undefined) {
    await child.write(`${JSON.stringify(request)}\n`);
  }
  return { child, completion };
}

export async function stopSidecar(child: Child, timeoutMs = STOP_TIMEOUT_MS): Promise<void> {
  const closed = activeChildren.get(child);
  if (!closed) return;
  // Why not kill(): it ends only the bootloader, which then cannot remove its extraction folder.
  await child.write(CANCEL_LINE).catch(() => undefined);
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timedOut = new Promise<"timeout">((resolve) => {
    timer = setTimeout(() => resolve("timeout"), timeoutMs);
  });
  try {
    const result = await Promise.race([closed.then(() => "closed" as const), timedOut]);
    if (result === "timeout") await child.kill();
  } finally {
    clearTimeout(timer);
  }
}

export async function stopAllSidecars(): Promise<void> {
  await Promise.allSettled([...activeChildren.keys()].map((child) => stopSidecar(child)));
}

export async function runSidecar(
  operation: string,
  request?: unknown,
  onEvent?: (event: PythonEvent) => void,
): Promise<PythonEvent[]> {
  const running = await spawnSidecar(operation, request, onEvent);
  return running.completion;
}

export async function loadModels(): Promise<ModelState> {
  const events = await runSidecar("list-models");
  const event = events.find((item) => item.type === "models");
  if (!event) {
    throw new Error("モデル一覧を取得できませんでした。");
  }
  return {
    models: event.models ?? [],
    roots: event.roots ?? [],
    catalog: event.catalog ?? [],
    qwenRuntime: event.qwenRuntime ?? null,
  };
}

export async function scanPaths(paths: string[]): Promise<string[]> {
  const events = await runSidecar("scan", { paths });
  return events.find((item) => item.type === "paths")?.paths ?? [];
}
