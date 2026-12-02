import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { open } from "@tauri-apps/plugin-dialog";
import type { Child } from "@tauri-apps/plugin-shell";
import {
  Check,
  CircleStop,
  Download,
  FileAudio2,
  FilePlus2,
  FolderOpen,
  Monitor,
  Moon,
  Play,
  RefreshCw,
  Sun,
  Trash2,
} from "lucide-react";
import { loadModels, runSidecar, scanPaths, spawnSidecar, stopAllSidecars, stopSidecar } from "./sidecar";
import { applyThemePreference, loadThemePreference, saveThemePreference } from "./theme";
import type { ThemePreference } from "./theme";
import type { ModelState, PythonEvent, TranscriptionRequest } from "./types";

const THEME_OPTIONS: { value: ThemePreference; label: string; Icon: typeof Sun }[] = [
  { value: "system", label: "システム設定に合わせる", Icon: Monitor },
  { value: "light", label: "ライトモード", Icon: Sun },
  { value: "dark", label: "ダークモード", Icon: Moon },
];

const EMPTY_MODELS: ModelState = { models: [], roots: [], catalog: [], qwenRuntime: null };
const MEDIA_EXTENSIONS = [
  "3g2", "3gp", "aac", "ac3", "aiff", "alac", "amr", "ape", "avi", "caf", "dts",
  "eac3", "f4a", "f4v", "flac", "flv", "m2ts", "m4a", "m4b", "m4v", "mka", "mkv",
  "mov", "mp2", "mp3", "mp4", "mpeg", "mpg", "oga", "ogg", "ogv", "opus",
  "rm", "rmvb", "vob", "wav", "webm", "wma", "wmv",
];

function fileName(path: string): string {
  return path.split(/[\\/]/).at(-1) ?? path;
}

function isSupportedMediaPath(path: string): boolean {
  const name = fileName(path);
  const dot = name.lastIndexOf(".");
  return dot > 0 && MEDIA_EXTENSIONS.includes(name.slice(dot + 1).toLowerCase());
}

function App() {
  const [files, setFiles] = useState<string[]>([]);
  const [models, setModels] = useState<ModelState>(EMPTY_MODELS);
  const [selectedModel, setSelectedModel] = useState("");
  const [selectedCatalog, setSelectedCatalog] = useState("");
  const [selectedRoot, setSelectedRoot] = useState("");
  const [language, setLanguage] = useState<string | null>("ja");
  const [outputFormat, setOutputFormat] = useState("md");
  const [device, setDevice] = useState("auto");
  const [sameDirectory, setSameDirectory] = useState(true);
  const [outputDirectory, setOutputDirectory] = useState<string | null>(null);
  const [enhanceSpeech, setEnhanceSpeech] = useState(false);
  const [overwrite, setOverwrite] = useState(false);
  const [activeTab, setActiveTab] = useState<"settings" | "models" | "log">("settings");
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [logs, setLogs] = useState<string[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [theme, setTheme] = useState<ThemePreference>(loadThemePreference);
  const activeChild = useRef<Child | null>(null);
  const cancelRequested = useRef(false);

  useEffect(() => {
    applyThemePreference(theme);
    saveThemePreference(theme);
  }, [theme]);

  const appendLog = useCallback((message: string) => {
    setLogs((current) => [...current.slice(-199), message]);
  }, []);

  const refreshModels = useCallback(async () => {
    try {
      const state = await loadModels();
      setModels(state);
      setSelectedModel((current) => current || state.models[0]?.path || "");
      setSelectedCatalog((current) => current || state.catalog[0]?.repoId || "");
      setSelectedRoot((current) => current || state.roots[0] || "");
    } catch (error) {
      appendLog(String(error));
    }
  }, [appendLog]);

  const addPaths = useCallback(async (paths: string[]) => {
    if (!paths.length) return;
    try {
      const supplied = [...files, ...paths];
      const discovered = await scanPaths(supplied);
      const merged = new Map<string, string>();
      for (const path of [...discovered, ...supplied.filter(isSupportedMediaPath)]) {
        merged.set(path.toLowerCase(), path);
      }
      const accepted = [...merged.values()].sort((left, right) => left.localeCompare(right));
      setFiles(accepted);
      if (!accepted.length) setNotice("対応する音声・動画ファイルが見つかりませんでした。");
    } catch (error) {
      setNotice(String(error));
    }
  }, [files]);

  useEffect(() => {
    if ("__TAURI_INTERNALS__" in window) {
      void refreshModels();
    }
  }, [refreshModels]);

  useEffect(() => {
    if (!("__TAURI_INTERNALS__" in window)) return;
    let unlisten: (() => void) | undefined;
    void getCurrentWebview().onDragDropEvent((event) => {
      if (event.payload.type === "enter" || event.payload.type === "over") setDragging(true);
      if (event.payload.type === "leave") setDragging(false);
      if (event.payload.type === "drop") {
        setDragging(false);
        void addPaths(event.payload.paths);
      }
    }).then((stop) => { unlisten = stop; });
    return () => unlisten?.();
  }, [addPaths]);

  useEffect(() => {
    if (!("__TAURI_INTERNALS__" in window)) return;
    const appWindow = getCurrentWindow();
    let closing = false;
    let unlisten: (() => void) | undefined;
    void appWindow.onCloseRequested((event) => {
      // Why not: letting a second close through would destroy the window, and the shell plugin
      // would then kill the bootloader, leaving its extraction folder behind.
      event.preventDefault();
      if (closing) return;
      closing = true;
      void appWindow.hide().catch(() => undefined);
      void stopAllSidecars().finally(() => appWindow.destroy());
    }).then((stop) => { unlisten = stop; });
    return () => unlisten?.();
  }, []);

  const catalogNote = useMemo(
    () => models.catalog.find((model) => model.repoId === selectedCatalog)?.note ?? "",
    [models.catalog, selectedCatalog],
  );

  async function chooseFiles() {
    const selected = await open({ multiple: true, filters: [{ name: "音声・動画", extensions: MEDIA_EXTENSIONS }] });
    if (selected) await addPaths(Array.isArray(selected) ? selected : [selected]);
  }

  async function chooseFolder() {
    const selected = await open({ directory: true, multiple: false });
    if (selected) await addPaths([selected]);
  }

  async function chooseOutputDirectory() {
    const selected = await open({ directory: true, multiple: false });
    if (selected) setOutputDirectory(selected);
  }

  function handleEvent(event: PythonEvent) {
    if (event.type === "log" && event.message) appendLog(event.message);
    if (event.type === "progress" && event.value !== undefined) setProgress(event.value);
    if (event.type === "error" && event.message) appendLog(event.message);
  }

  async function startTranscription() {
    if (!files.length) return setNotice("文字起こしするファイルを追加してください。");
    if (!selectedModel) return setNotice("モデル管理から文字起こしモデルをダウンロードしてください。");
    if (!sameDirectory && !outputDirectory) return setNotice("出力フォルダを選択してください。");
    const request: TranscriptionRequest = {
      inputs: files,
      modelPath: selectedModel,
      language,
      outputFormat,
      outputDir: sameDirectory ? null : outputDirectory,
      device,
      enhanceSpeech,
      overwrite,
    };
    setBusy(true);
    setProgress(0);
    setActiveTab("log");
    try {
      const running = await spawnSidecar("transcribe", request, handleEvent);
      activeChild.current = running.child;
      const events = await running.completion;
      const complete = events.find((event) => event.type === "transcription-complete");
      const count = complete?.outputs?.length ?? 0;
      const silentCount = complete?.silent?.length ?? 0;
      setNotice(
        silentCount > 0
          ? `${count}件を保存しました。うち${silentCount}件は音声を検出できませんでした。`
          : `${count}件の文字起こしを保存しました。`,
      );
      setProgress(100);
    } catch (error) {
      if (cancelRequested.current) {
        appendLog("処理をキャンセルしました。");
      } else {
        setNotice(`文字起こしに失敗しました: ${String(error)}`);
      }
    } finally {
      cancelRequested.current = false;
      activeChild.current = null;
      setBusy(false);
    }
  }

  async function cancelTranscription() {
    const child = activeChild.current;
    if (!child || cancelRequested.current) return;
    cancelRequested.current = true;
    appendLog("キャンセルしています…");
    try {
      await stopSidecar(child);
    } catch (error) {
      appendLog(String(error));
    }
  }

  async function downloadModel() {
    if (!selectedCatalog || !selectedRoot) return setNotice("モデルと保存先を選択してください。");
    setDownloading(true);
    setActiveTab("log");
    try {
      await runSidecar("download-model", { repoId: selectedCatalog, root: selectedRoot }, handleEvent);
      await refreshModels();
      setNotice("モデルのダウンロードが完了しました。");
    } catch (error) {
      setNotice(`モデルのダウンロードに失敗しました: ${String(error)}`);
    } finally {
      setDownloading(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="app-header">
        <div className="theme-switch" role="group" aria-label="外観">
          {THEME_OPTIONS.map(({ value, label, Icon }) => (
            <button
              aria-label={label}
              aria-pressed={theme === value}
              className={theme === value ? "active" : ""}
              key={value}
              onClick={() => setTheme(value)}
              title={label}
              type="button"
            >
              <Icon size={15} />
            </button>
          ))}
        </div>
      </header>

      <section className="workspace">
        <article className="panel files-panel">
          <div className="panel-heading">
            <h2>入力ファイル</h2>
            <span className="count-badge">{files.length}件</span>
          </div>
          <button className={`drop-zone ${dragging ? "is-dragging" : ""}`} onClick={chooseFiles} type="button">
            <strong>音声・動画をここにドロップ</strong>
            <small>またはクリックしてファイルを選択</small>
            <span className="formats">M4A · AAC · MP3 · WAV · MP4 · MOV · MKV · WebM など</span>
          </button>
          <div className="file-actions">
            <button type="button" onClick={chooseFiles}><FilePlus2 size={16} />ファイル</button>
            <button type="button" onClick={chooseFolder}><FolderOpen size={16} />フォルダ</button>
            <button className="quiet danger" type="button" onClick={() => setFiles([])}><Trash2 size={16} />すべて削除</button>
          </div>
          <div className="file-list">
            {files.length === 0 ? (
              <div className="empty-state"><span>ファイルはまだありません</span></div>
            ) : files.map((path) => (
              <div className="file-row" key={path}>
                <FileAudio2 size={18} />
                <div><strong>{fileName(path)}</strong><small>{path}</small></div>
                <button aria-label={`${fileName(path)}を削除`} onClick={() => setFiles((items) => items.filter((item) => item !== path))}><Trash2 size={15} /></button>
              </div>
            ))}
          </div>
        </article>

        <article className="panel settings-panel">
          <nav className="tabs" aria-label="設定タブ">
            <button className={activeTab === "settings" ? "active" : ""} onClick={() => setActiveTab("settings")}>文字起こし</button>
            <button className={activeTab === "models" ? "active" : ""} onClick={() => setActiveTab("models")}>モデル管理</button>
            <button className={activeTab === "log" ? "active" : ""} onClick={() => setActiveTab("log")}>ログ</button>
          </nav>

          {activeTab === "settings" && <div className="tab-content form-stack">
            <label><span>文字起こしモデル</span><div className="inline-control"><select value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}><option value="">モデルを選択</option>{models.models.map((model) => <option value={model.path} key={model.path}>{model.name}</option>)}</select><button title="モデル一覧を更新" onClick={refreshModels}><RefreshCw size={16} /></button></div>{models.models.some((model) => model.path === selectedModel && model.kind === "qwen-asr") && !models.qwenRuntime && <small className="field-note">Qwenランタイムが見つかりません。</small>}</label>
            <div className="two-columns">
              <label><span>言語</span><select value={language ?? "auto"} onChange={(event) => setLanguage(event.target.value === "auto" ? null : event.target.value)}><option value="ja">日本語</option><option value="ja+en">日本語＋英語</option><option value="auto">自動判定</option><option value="en">英語</option><option value="zh">中国語</option><option value="ko">韓国語</option></select></label>
              <label><span>出力形式</span><select value={outputFormat} onChange={(event) => setOutputFormat(event.target.value)}><option value="md">Markdown</option><option value="txt">TXT</option><option value="srt">SRT</option><option value="vtt">VTT</option><option value="json">JSON</option></select></label>
            </div>
            <label><span>実行デバイス</span><select value={device} onChange={(event) => setDevice(event.target.value)}><option value="auto">自動（NVIDIA GPU優先）</option><option value="cuda">NVIDIA GPU</option><option value="cpu">CPU</option></select></label>
            <div className="setting-card"><label className="check-row"><input type="checkbox" checked={sameDirectory} onChange={(event) => setSameDirectory(event.target.checked)} /><span>元ファイルと同じフォルダに保存する</span></label>{!sameDirectory && <button className="path-button" onClick={chooseOutputDirectory}><FolderOpen size={16} />{outputDirectory ?? "出力フォルダを選択"}</button>}</div>
            <label className="check-row"><input type="checkbox" checked={enhanceSpeech} onChange={(event) => setEnhanceSpeech(event.target.checked)} /><span>音声を補正する（ノイズ軽減・音量の均一化）</span></label>
            <label className="check-row"><input type="checkbox" checked={overwrite} onChange={(event) => setOverwrite(event.target.checked)} /><span>同名の出力ファイルを上書きする</span></label>
          </div>}

          {activeTab === "models" && <div className="tab-content form-stack">
            <label><span>ダウンロードするモデル</span><select value={selectedCatalog} onChange={(event) => setSelectedCatalog(event.target.value)}>{models.catalog.map((model) => <option value={model.repoId} key={model.repoId}>{model.label}</option>)}</select><small className="field-note">{catalogNote}</small></label>
            <label><span>モデル保存先</span><select value={selectedRoot} onChange={(event) => setSelectedRoot(event.target.value)}>{models.roots.map((root) => <option value={root} key={root}>{root}</option>)}</select><small className="field-note">保存先はE:またはD:ドライブに限定されます。</small></label>
            <button className="download-button" disabled={downloading} onClick={downloadModel}><Download size={16} />{downloading ? "ダウンロード中…" : "ダウンロード"}</button>
            <div className="installed-models"><h3>インストール済みモデル</h3>{models.models.length ? models.models.map((model) => <div className="installed-row" key={model.path}><Check size={15} /><div><strong>{model.name}</strong>{model.kind === "qwen-asr" && <small>Qwen（transformers形式）</small>}<small>{model.path}</small></div></div>) : <p>ありません。</p>}</div>
          </div>}

          {activeTab === "log" && <div className="tab-content log-view">{logs.length ? logs.map((line, index) => <div key={`${index}-${line}`}>{line}</div>) : <span>処理ログはここに表示されます。</span>}</div>}
        </article>
      </section>

      <footer className="action-bar">
        <div className="progress-wrap"><div className="progress-track"><span style={{ width: `${progress}%` }} /></div><small>{busy ? `処理中 ${progress}%` : "待機中"}</small></div>
        {busy ? <button className="cancel-button" onClick={cancelTranscription}><CircleStop size={16} />キャンセル</button> : <button className="start-button" onClick={startTranscription}><Play size={15} fill="currentColor" />文字起こしを開始</button>}
      </footer>

      {notice && <div className="toast" role="status"><span>{notice}</span><button onClick={() => setNotice(null)}>閉じる</button></div>}
    </main>
  );
}

export default App;
