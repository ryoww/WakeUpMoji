import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";
import App from "./App";

const mocks = vi.hoisted(() => ({
  destroy: vi.fn(),
  killAllSidecars: vi.fn(),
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
    onCloseRequested: mocks.onCloseRequested,
  }),
}));

vi.mock("./sidecar", () => ({
  killAllSidecars: mocks.killAllSidecars,
  loadModels: vi.fn().mockResolvedValue({ models: [], roots: ["E:\\WakeUpMoji\\models"], catalog: [], qwenRuntime: null }),
  scanPaths: mocks.scanPaths,
  runSidecar: vi.fn(),
  spawnSidecar: vi.fn(),
}));

describe("App", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.destroy.mockResolvedValue(undefined);
    mocks.killAllSidecars.mockResolvedValue(undefined);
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

  it("stops sidecars and destroys the window when close is requested", async () => {
    let closeHandler: ((event: { preventDefault: () => void }) => void) | undefined;
    mocks.onCloseRequested.mockImplementation(async (handler) => {
      closeHandler = handler;
      return vi.fn();
    });
    Object.defineProperty(window, "__TAURI_INTERNALS__", { configurable: true, value: {} });
    const preventDefault = vi.fn();

    render(<App />);
    await waitFor(() => expect(closeHandler).toBeDefined());
    await act(async () => closeHandler?.({ preventDefault }));
    await waitFor(() => expect(mocks.destroy).toHaveBeenCalledOnce());

    expect(preventDefault).toHaveBeenCalledOnce();
    expect(mocks.killAllSidecars).toHaveBeenCalledOnce();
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
