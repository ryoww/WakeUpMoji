import { Command } from "@tauri-apps/plugin-shell";
import type { Child } from "@tauri-apps/plugin-shell";
import type { ModelState, PythonEvent } from "./types";

const SIDECAR = "binaries/wakeupmoji-python";
const activeChildren = new Set<Child>();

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

  const releaseChild = () => {
    finished = true;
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
  if (!finished) activeChildren.add(child);
  if (request !== undefined) {
    await child.write(`${JSON.stringify(request)}\n`);
  }
  return { child, completion };
}

export async function killAllSidecars(): Promise<void> {
  const children = [...activeChildren];
  activeChildren.clear();
  await Promise.allSettled(children.map((child) => child.kill()));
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
