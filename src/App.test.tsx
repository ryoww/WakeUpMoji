import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";
import App from "./App";

const mocks = vi.hoisted(() => ({
  destroy: vi.fn(),
  hide: vi.fn(),
  loadModels: vi.fn(),
  spawnSidecar: vi.fn(),
  stopAllSidecars: vi.fn(),
  stopSidecar: vi.fn(),
  onCloseRequested: vi.fn(),
  onDragDropEvent: vi.fn(),
  scanPaths: vi.fn(),
}));

vi.mock("@tauri-apps/api/webview", () => ({
  getCurrentWebview: () => ({ onDragDropEvent: mocks.onDragDropEvent }),
}));

vi.mock("@tauri-apps/api/window", () => ({
  getCurrentWindow: () => ({
    destroy: mocks.destroy,
    hide: mocks.hide,
    onCloseRequested: mocks.onCloseRequested,
  }),
}));

vi.mock("./sidecar", () => ({
  stopAllSidecars: mocks.stopAllSidecars,
  stopSidecar: mocks.stopSidecar,
  loadModels: mocks.loadModels,
  scanPaths: mocks.scanPaths,
  runSidecar: vi.fn(),
  spawnSidecar: mocks.spawnSidecar,
}));

describe("App", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.destroy.mockResolvedValue(undefined);
    mocks.hide.mockResolvedValue(undefined);
    mocks.stopAllSidecars.mockResolvedValue(undefined);
    mocks.stopSidecar.mockResolvedValue(undefined);
    mocks.loadModels.mockResolvedValue({ models: [], roots: ["E:\\WakeUpMoji\\models"], catalog: [], qwenRuntime: null });
    mocks.onCloseRequested.mockResolvedValue(vi.fn());
    mocks.onDragDropEvent.mockResolvedValue(vi.fn());
    mocks.scanPaths.mockResolvedValue([]);
    Reflect.deleteProperty(window, "__TAURI_INTERNALS__");
  });

  afterEach(() => {
    Reflect.deleteProperty(window, "__TAURI_INTERNALS__");
    document.documentElement.removeAttribute("data-theme");
    window.localStorage.clear();
  });

  it("shows the primary transcription workflow", async () => {
    render(<App />);

    expect(screen.getByRole("heading", { name: "入力ファイル" })).toBeInTheDocument();
    expect(screen.getByText("音声・動画をここにドロップ")).toBeInTheDocument();
    expect(screen.getByText(/M4A · AAC/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /文字起こしを開始/ })).toBeInTheDocument();
    expect(await screen.findByText("0件")).toBeInTheDocument();
  });

  it("hides the window, stops sidecars once, and destroys the window only after they stop", async () => {
    let closeHandler: ((event: { preventDefault: () => void }) => void) | undefined;
    mocks.onCloseRequested.mockImplementation(async (handler) => {
      closeHandler = handler;
      return vi.fn();
    });
    let finishStopping: () => void = () => undefined;
    mocks.stopAllSidecars.mockReturnValue(new Promise<void>((resolve) => {
      finishStopping = resolve;
    }));
    Object.defineProperty(window, "__TAURI_INTERNALS__", { configurable: true, value: {} });
    const firstPrevent = vi.fn();
    const secondPrevent = vi.fn();

    render(<App />);
    await waitFor(() => expect(closeHandler).toBeDefined());
    await act(async () => closeHandler?.({ preventDefault: firstPrevent }));
    await act(async () => closeHandler?.({ preventDefault: secondPrevent }));

    expect(firstPrevent).toHaveBeenCalledOnce();
    expect(secondPrevent).toHaveBeenCalledOnce();
    expect(mocks.hide).toHaveBeenCalled();
    expect(mocks.stopAllSidecars).toHaveBeenCalledOnce();
    expect(mocks.destroy).not.toHaveBeenCalled();

    await act(async () => finishStopping());
    await waitFor(() => expect(mocks.destroy).toHaveBeenCalledOnce());
  });

  it("logs a cancellation instead of a failure when a running transcription is cancelled", async () => {
    let dragHandler: ((event: { payload: { type: string; paths: string[] } }) => void) | undefined;
    mocks.onDragDropEvent.mockImplementation(async (handler) => {
      dragHandler = handler;
      return vi.fn();
    });
    mocks.loadModels.mockResolvedValue({
      models: [{ name: "model", path: "E:\\models\\model", kind: "faster-whisper" }],
      roots: ["E:\\WakeUpMoji\\models"],
      catalog: [],
      qwenRuntime: null,
    });
    const child = { kill: vi.fn(), write: vi.fn() };
    let rejectCompletion: (reason: Error) => void = () => undefined;
    const completion = new Promise<never>((_resolve, reject) => {
      rejectCompletion = reject;
    });
    mocks.spawnSidecar.mockResolvedValue({ child, completion });
    Object.defineProperty(window, "__TAURI_INTERNALS__", { configurable: true, value: {} });

    render(<App />);
    await waitFor(() => expect(dragHandler).toBeDefined());
    await act(async () => dragHandler?.({
      payload: { type: "drop", paths: ["C:\\recordings\\meeting.m4a"] },
    }));
    await screen.findByText("meeting.m4a");
    await waitFor(() => expect(mocks.loadModels).toHaveBeenCalled());
    fireEvent.click(await screen.findByRole("button", { name: /文字起こしを開始/ }));
    fireEvent.click(await screen.findByRole("button", { name: /キャンセル/ }));

    await waitFor(() => expect(mocks.stopSidecar).toHaveBeenCalledWith(child));
    await act(async () => rejectCompletion(new Error("exit code 130")));

    expect(await screen.findByText("処理をキャンセルしました。")).toBeInTheDocument();
    expect(screen.queryByText(/文字起こしに失敗しました/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /文字起こしを開始/ })).toBeInTheDocument();
  });

  it("sends ja+en as the language when Japanese plus English is selected", async () => {
    let dragHandler: ((event: { payload: { type: string; paths: string[] } }) => void) | undefined;
    mocks.onDragDropEvent.mockImplementation(async (handler) => {
      dragHandler = handler;
      return vi.fn();
    });
    mocks.loadModels.mockResolvedValue({
      models: [{ name: "model", path: "E:\\models\\model", kind: "faster-whisper" }],
      roots: ["E:\\WakeUpMoji\\models"],
      catalog: [],
      qwenRuntime: null,
    });
    mocks.spawnSidecar.mockResolvedValue({
      child: { kill: vi.fn(), write: vi.fn() },
      completion: new Promise<never>(() => undefined),
    });
    Object.defineProperty(window, "__TAURI_INTERNALS__", { configurable: true, value: {} });

    render(<App />);
    await waitFor(() => expect(dragHandler).toBeDefined());
    await act(async () => dragHandler?.({
      payload: { type: "drop", paths: ["C:\\recordings\\meeting.m4a"] },
    }));
    await screen.findByText("meeting.m4a");
    await waitFor(() => expect(mocks.loadModels).toHaveBeenCalled());
    const option = await screen.findByRole("option", { name: "日本語＋英語" });
    fireEvent.change(option.closest("select") as HTMLSelectElement, { target: { value: "ja+en" } });
    fireEvent.click(await screen.findByRole("button", { name: /文字起こしを開始/ }));

    await waitFor(() => expect(mocks.spawnSidecar).toHaveBeenCalled());
    expect(mocks.spawnSidecar.mock.calls[0][1]).toMatchObject({ language: "ja+en" });
  });

  it("keeps a dropped m4a file when the sidecar scan returns no paths", async () => {
    let dragHandler: ((event: { payload: { type: string; paths: string[] } }) => void) | undefined;
    mocks.onDragDropEvent.mockImplementation(async (handler) => {
      dragHandler = handler;
      return vi.fn();
    });
    Object.defineProperty(window, "__TAURI_INTERNALS__", { configurable: true, value: {} });

    render(<App />);
    await waitFor(() => expect(dragHandler).toBeDefined());
    await act(async () => dragHandler?.({
      payload: { type: "drop", paths: ["C:\\recordings\\meeting.m4a"] },
    }));

    expect(await screen.findByText("meeting.m4a")).toBeInTheDocument();
    expect(screen.queryByText("対応する音声・動画ファイルが見つかりませんでした。")).not.toBeInTheDocument();
  });

  it("follows the OS theme until a theme is chosen", () => {
    render(<App />);

    expect(document.documentElement).not.toHaveAttribute("data-theme");

    fireEvent.click(screen.getByRole("button", { name: "ダークモード" }));
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");

    fireEvent.click(screen.getByRole("button", { name: "ライトモード" }));
    expect(document.documentElement).toHaveAttribute("data-theme", "light");

    fireEvent.click(screen.getByRole("button", { name: "システム設定に合わせる" }));
    expect(document.documentElement).not.toHaveAttribute("data-theme");
  });

  it("restores the chosen theme on the next launch", () => {
    const first = render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "ダークモード" }));
    first.unmount();
    document.documentElement.removeAttribute("data-theme");

    render(<App />);

    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    expect(screen.getByRole("button", { name: "ダークモード" })).toHaveAttribute("aria-pressed", "true");
  });
});
