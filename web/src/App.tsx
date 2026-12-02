import React from "react";
import { Clock3, Moon, Plus, Search, Sun, Trash2, UploadCloud, X, FileDown, Settings, FlaskConical, Boxes } from "lucide-react";
import * as Dialog from "@radix-ui/react-dialog";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { useMutation } from "@tanstack/react-query";
import { screenDocument, openProgressStream, downloadPdf, downloadJson, type ScreeningResponse, type ApiError } from "./api/client";
import { clearHistory, deleteHistory, listHistory, saveHistory } from "./history";
import { PIPELINE_STAGES, useScreenStore, type Stage } from "./store";
import UploadBench from "./components/UploadBench";
import PipelineStatus from "./components/PipelineStatus";
import EvidenceViewer from "./components/EvidenceViewer";
const VerdictPanel = React.lazy(() => import("./components/VerdictPanel"));
import ReasonsList from "./components/ReasonsList";
import ModuleBreakdown from "./components/ModuleBreakdown";
import FieldsTable from "./components/FieldsTable";
import ReviewerDecision from "./components/ReviewerDecision";
const ResearchPage = React.lazy(() => import("./pages/ResearchPage"));
const ModelsPage = React.lazy(() => import("./pages/ModelsPage"));
const SettingsPage = React.lazy(() => import("./pages/SettingsPage"));

function App() {
  const [path, setPath] = React.useState(window.location.pathname);
  const navigate = React.useCallback((next: string) => { window.history.pushState({}, "", next); setPath(next); }, []);
  React.useEffect(() => { const onPopState = () => setPath(window.location.pathname); window.addEventListener("popstate", onPopState); return () => window.removeEventListener("popstate", onPopState); }, []);
  const { result, theme, stages, setResult, setStages, setTheme } = useScreenStore();
  const { decision, note } = useScreenStore();
  const [history, setHistory] = React.useState<ScreeningResponse[]>([]);
  const [selfie, setSelfie] = React.useState<File | null>(null);
  const [activeReason, setActiveReason] = React.useState<string>();
  const [error, setError] = React.useState<ApiError | null>(null);
  const [historyOpen, setHistoryOpen] = React.useState(false);
  const mutation = useMutation({
    mutationFn: ({ file, selfieFile }: { file: File; selfieFile: File | null }) => {
      const settings = JSON.parse(localStorage.getItem("docscreen-modules") ?? "{}") as Record<string, boolean>;
      const enabled = ["quality", "ocr", "forensics", "layout", "codes", "face", "metadata", "presentation"]
        .filter((name) => settings[name] !== false);
      return screenDocument(file, selfieFile, "unknown", enabled);
    },
    onMutate: () => { setError(null); setResult(null); setStages(PIPELINE_STAGES.map((name) => ({ name, status: "running" }))); },
    onSuccess: async (screening) => {
      setResult(screening);
      await saveHistory(screening);
      setHistory(await listHistory());
      const source = openProgressStream(screening.id, (event) => {
        setStages((current) => current.map((stage): Stage => stage.name === event.stage ? { ...stage, status: event.status === "done" ? "done" : "running", elapsed: event.elapsed_ms } : stage));
      }, () => setStages((current) => current.map((stage) => ({ ...stage, status: "done" }))));
      return () => source.close();
    },
    onError: (reason) => {
      const candidate = reason as Partial<ApiError>;
      setError(candidate.how_to_fix ? candidate as ApiError : { code: "screen_failed", message: "The document could not be screened.", how_to_fix: "Check the image and confirm the API server is running, then try again." });
      setStages(PIPELINE_STAGES.map((name) => ({ name, status: "waiting" })));
    },
  });

  React.useEffect(() => { listHistory().then(setHistory).catch(() => setHistory([])); }, []);
  React.useEffect(() => { document.documentElement.className = theme === "light" ? "" : `theme-${theme}`; }, [theme]);

  const loadHistory = (item: ScreeningResponse) => { setResult(item); setHistoryOpen(false); setActiveReason(undefined); };
  const start = (file: File) => mutation.mutate({ file, selfieFile: selfie });
  const removeAll = async () => { await clearHistory(); setHistory([]); setResult(null); };
  if (path === "/research") return <React.Suspense fallback={<PageLoading />}><ResearchPage onBack={() => navigate("/")} /></React.Suspense>;
  if (path === "/models") return <React.Suspense fallback={<PageLoading />}><ModelsPage onBack={() => navigate("/")} /></React.Suspense>;
  if (path === "/settings") return <React.Suspense fallback={<PageLoading />}><SettingsPage onBack={() => navigate("/")} /></React.Suspense>;

  return (
    <div className="bench min-h-screen">
      <header className="sticky top-0 z-20 border-b border-[#D5D9DE] bg-[var(--plate,#fff)]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1680px] items-center justify-between gap-4 px-4 py-3 lg:px-6">
          <div className="flex items-center gap-3"><div className="flex h-9 w-9 items-center justify-center bg-[#12161C] text-white"><Search size={18} /></div><div><h1 className="text-[17px] font-semibold">DocScreen</h1><p className="eyebrow">Examination bench</p></div></div>
          <div className="flex items-center gap-2">
            <button className="instrument-button" aria-label="Open research page" onClick={() => navigate("/research")}><FlaskConical size={16} /><span className="hidden sm:inline">Research</span></button>
            <button className="instrument-button" aria-label="Open models page" onClick={() => navigate("/models")}><Boxes size={16} /><span className="hidden sm:inline">Models</span></button>
            <button className="instrument-button" onClick={() => navigate("/settings")} aria-label="Settings"><Settings size={16} /><span className="hidden sm:inline">Settings</span></button>
            <DropdownMenu.Root><DropdownMenu.Trigger className="instrument-button" aria-label="Change theme">{theme === "dark" ? <Moon size={16} /> : <Sun size={16} />}<span className="hidden sm:inline">Theme</span></DropdownMenu.Trigger><DropdownMenu.Portal><DropdownMenu.Content className="z-30 rounded-md border border-[#D5D9DE] bg-white p-1 shadow-lg"><DropdownMenu.Item className="cursor-pointer rounded px-3 py-2 text-[14px] hover:bg-[#ECEEF0]" onSelect={() => setTheme("light")}>Light theme</DropdownMenu.Item><DropdownMenu.Item className="cursor-pointer rounded px-3 py-2 text-[14px] hover:bg-[#ECEEF0]" onSelect={() => setTheme("dark")}>Dark theme</DropdownMenu.Item><DropdownMenu.Item className="cursor-pointer rounded px-3 py-2 text-[14px] hover:bg-[#ECEEF0]" onSelect={() => setTheme("contrast")}>High contrast</DropdownMenu.Item></DropdownMenu.Content></DropdownMenu.Portal></DropdownMenu.Root>
            <button className="instrument-button" aria-label="Clear everything" onClick={removeAll}><Trash2 size={16} /><span className="hidden sm:inline">Clear everything</span></button>
            <Dialog.Root open={historyOpen} onOpenChange={setHistoryOpen}><Dialog.Trigger className="instrument-button lg:hidden"><Clock3 size={16} /> History</Dialog.Trigger><Dialog.Portal><Dialog.Overlay className="fixed inset-0 z-30 bg-[#12161C]/60" /><Dialog.Content className="fixed inset-y-0 left-0 z-40 w-[min(88vw,340px)] overflow-y-auto bg-white p-5 shadow-xl"><HistoryList history={history} onSelect={loadHistory} onDelete={async (id) => { await deleteHistory(id); setHistory(await listHistory()); }} /><Dialog.Close className="instrument-button mt-5">Close</Dialog.Close></Dialog.Content></Dialog.Portal></Dialog.Root>
          </div>
        </div>
      </header>
      <main className="mx-auto grid max-w-[1680px] gap-4 p-4 lg:grid-cols-[220px_minmax(0,1fr)_380px] lg:gap-5 lg:p-6">
        <aside className="hidden lg:block" aria-label="Screening history"><HistoryList history={history} onSelect={loadHistory} onDelete={async (id) => { await deleteHistory(id); setHistory(await listHistory()); }} /><button className="instrument-button mt-3 w-full justify-center" onClick={() => setResult(null)}><Plus size={16} /> New screen</button></aside>
        <div className="min-w-0 space-y-4">
          {result ? <><EvidenceViewer result={result} activeReason={activeReason} onRegion={(id) => { const reason = result.reasons.find((item) => item.region_ids.includes(id)); if (reason) setActiveReason(reason.id); }} /><div className="flex flex-wrap gap-2"><button className="instrument-button" onClick={() => void downloadPdf(result.id, decision, note)}><FileDown size={16} /> Download report</button><button className="instrument-button" onClick={() => downloadJson(result, decision, note)}><FileDown size={16} /> Download JSON</button></div></> : <EmptyViewer onUpload={start} busy={mutation.isPending} />}
          {!result && <UploadBench onFile={start} onSelfie={setSelfie} selfie={selfie} />}
          {mutation.isPending && <PipelineStatus stages={stages} />}
          {error && <ErrorPlate error={error} onDismiss={() => setError(null)} />}
          {result && <React.Suspense fallback={<div className="panel h-40 animate-pulse" aria-label="Loading result summary" />}><div className="space-y-4 lg:hidden"><VerdictPanel result={result} /><ReasonsList result={result} activeReason={activeReason} onReason={setActiveReason} /><ModuleBreakdown result={result} /><FieldsTable result={result} /><ReviewerDecision resultId={result.id} /></div></React.Suspense>}
        </div>
        <aside className="hidden space-y-5 lg:block" aria-label="Screening findings">{result ? <React.Suspense fallback={<div className="panel h-40 animate-pulse" aria-label="Loading result summary" />}><><VerdictPanel result={result} /><ReasonsList result={result} activeReason={activeReason} onReason={setActiveReason} /><ModuleBreakdown result={result} /><FieldsTable result={result} /><ReviewerDecision resultId={result.id} /></></React.Suspense> : <PipelineStatus stages={stages} />}</aside>
      </main>
      <footer className="mx-auto max-w-[1680px] px-4 pb-6 text-[13px] text-[#5B6675] lg:px-6">Uploads and generated overlays are deleted automatically after the configured retention period. Review locally stored history with care.</footer>
    </div>
  );
}

function EmptyViewer({ onUpload, busy }: { onUpload: (file: File) => void; busy: boolean }) {
  const inputRef = React.useRef<HTMLInputElement>(null);
  return <section className="viewer-grid flex min-h-[360px] flex-col items-center justify-center p-8 text-center text-white lg:min-h-[590px]"><UploadCloud size={38} className="mb-4 text-[#FCA50A]" /><h2 className="text-[22px] font-semibold">The evidence viewer is ready</h2><p className="mt-2 max-w-md text-[15px] leading-6 text-[#A4AFBD]">Start with a clear image of the full document. The viewer will keep the original capture and each available evidence layer together.</p><button className="instrument-button mt-6 !border-[#FCA50A] !bg-[#FCA50A] !text-[#12161C]" disabled={busy} onClick={() => inputRef.current?.click()}>{busy ? "Screening…" : "Choose document image"}</button><input ref={inputRef} className="hidden" type="file" accept="image/png,image/jpeg,image/webp" onChange={(event) => { const file = event.target.files?.[0]; if (file) onUpload(file); }} /></section>;
}

function PageLoading() { return <main className="bench flex min-h-screen items-center justify-center p-8 text-[15px] text-[#5B6675]" role="status">Loading examination page…</main>; }

function HistoryList({ history, onSelect, onDelete }: { history: ScreeningResponse[]; onSelect: (item: ScreeningResponse) => void; onDelete: (id: string) => void }) {
  return <section aria-labelledby="history-heading"><div className="mb-3 flex items-center justify-between"><div><p className="eyebrow">Archive</p><h2 id="history-heading" className="mt-1 text-[17px] font-semibold">History</h2></div><Clock3 size={17} className="text-[#5B6675]" /></div><div className="grid gap-1">{history.length ? history.map((item) => <div key={item.id} className="group flex items-center gap-1"><button className="min-w-0 flex-1 border-l-2 border-transparent px-2 py-2 text-left hover:border-[#3E5C8A] hover:bg-white"><span className="block truncate text-[14px]" onClick={() => onSelect(item)}>{item.doc_type || "Unknown document"}</span><span className="block text-[12px] text-[#5B6675]">{new Date(item.created_at).toLocaleString()}</span></button><button className="hidden p-1 text-[#5B6675] hover:text-[#B42318] group-hover:block" onClick={() => onDelete(item.id)} aria-label="Delete screening from history"><X size={14} /></button></div>) : <p className="border border-dashed border-[#D5D9DE] p-3 text-[13px] text-[#5B6675]">No local screenings yet. Start an examination to keep it here.</p>}</div></section>;
}

function ErrorPlate({ error, onDismiss }: { error: ApiError; onDismiss: () => void }) {
  return <div role="alert" className="border border-[#B42318] bg-[#FFF4F2] p-4 text-[#B42318]"><div className="flex justify-between gap-3"><div><p className="text-[15px] font-semibold">{error.message}</p><p className="mt-1 text-[14px]">{error.how_to_fix}</p></div><button onClick={onDismiss} aria-label="Dismiss error"><X size={17} /></button></div></div>;
}

export default App;
