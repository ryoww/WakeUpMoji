import { render, screen } from "@testing-library/react";
import { vi } from "vitest";
import App from "./App";

vi.mock("@tauri-apps/api/webview", () => ({
  getCurrentWebview: () => ({ onDragDropEvent: vi.fn().mockResolvedValue(vi.fn()) }),
}));

vi.mock("./sidecar", () => ({
  loadModels: vi.fn().mockResolvedValue({ models: [], roots: ["E:\\WakeUpMoji\\models"], catalog: [] }),
  scanPaths: vi.fn().mockResolvedValue([]),
  runSidecar: vi.fn(),
  spawnSidecar: vi.fn(),
}));

describe("App", () => {
  it("shows the primary transcription workflow", async () => {
    render(<App />);

    expect(screen.getByRole("heading", { name: "WakeUpMoji" })).toBeInTheDocument();
    expect(screen.getByText("音声・動画をここにドロップ")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /文字起こしを開始/ })).toBeInTheDocument();
    expect(await screen.findByText("0件")).toBeInTheDocument();
  });
});
