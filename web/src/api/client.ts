import type { components } from "./types";

export type ScreeningResponse = components["schemas"]["ScreeningResponse"];
export type DemoSample = { name: string; url: string };
export type ApiError = { code: string; message: string; how_to_fix: string };
export type ExperimentRow = Record<string, string | number | null>;
export type ExperimentTable = { name: string; columns: string[]; rows: ExperimentRow[] };
export type ModelCard = { model: string; use: string; license: string; weights: string; size?: string; cpu_time?: string; limits?: string; status?: string };
export type ClaimStatus = "supported" | "partly supported" | "not supported" | "not yet run";
export type ClaimModel = {
  model: string;
  status: ClaimStatus;
  summary: string;
  files: string[];
  numbers: Record<string, string | number | null>;
};
export type ResearchClaim = {
  id: string;
  title: string;
  status: ClaimStatus;
  rule: string;
  summary: string;
  files: string[];
  numbers: Record<string, string | number | null>;
  models?: ClaimModel[];
};
export type ClaimsResponse = { status?: string; claims: ResearchClaim[] };

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");

export function apiUrl(path: string): string {
  return path.startsWith("http") ? path : `${API_BASE}${path}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), init);
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as ApiError | null;
    throw body ?? {
      code: "request_failed",
      message: `Request failed with status ${response.status}`,
      how_to_fix: "Check that the API server is running and try again.",
    };
  }
  return response.json() as Promise<T>;
}

export async function screenDocument(
  file: File,
  selfie?: File | null,
  documentType = "unknown",
  enabledModules?: string[],
) {
  const form = new FormData();
  form.append("image", file);
  form.append("document_type", documentType);
  if (selfie) form.append("reference_selfie", selfie);
  if (enabledModules) form.append("enabled_modules", enabledModules.join(","));
  return request<ScreeningResponse>("/api/screen", { method: "POST", body: form });
}

export function fetchResult(id: string) {
  return request<ScreeningResponse>(`/api/results/${encodeURIComponent(id)}`);
}

export function fetchExperiments() {
  return request<{ tables: ExperimentTable[] }>("/api/experiments");
}

export function fetchClaims() {
  return request<ClaimsResponse>("/api/claims");
}

export function fetchModels() {
  return request<{ models: ModelCard[] }>("/api/models");
}

export async function downloadPdf(id: string, decision?: string, note?: string) {
  const response = await fetch(apiUrl(`/api/results/${encodeURIComponent(id)}/report.pdf`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reviewer_decision: decision ?? null, reviewer_note: note ?? null }),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null) as ApiError | null;
    throw body ?? { code: "report_failed", message: "The report could not be generated.", how_to_fix: "Try again or download the JSON report." };
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `docscreen-${id}.pdf`;
  anchor.click();
  URL.revokeObjectURL(url);
}

export function downloadJson(result: ScreeningResponse, decision?: string, note?: string) {
  const payload = { ...result, reviewer_decision: decision ?? null, reviewer_note: note ?? null, exported_at: new Date().toISOString() };
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `docscreen-${result.id}.json`;
  anchor.click();
  URL.revokeObjectURL(url);
}

export async function fetchDemoSamples() {
  return request<{ samples: DemoSample[] }>("/api/demo-samples");
}

export async function fetchDemoFile(sample: DemoSample): Promise<File> {
  const response = await fetch(apiUrl(sample.url));
  if (!response.ok) throw new Error("The sample document could not be loaded.");
  const blob = await response.blob();
  return new File([blob], `${sample.name}.png`, { type: blob.type || "image/png" });
}

export function openProgressStream(
  id: string,
  onProgress: (event: { stage: string; status: string; elapsed_ms?: number }) => void,
  onComplete: () => void,
) {
  const source = new EventSource(apiUrl(`/api/screen/stream?id=${encodeURIComponent(id)}`));
  source.addEventListener("progress", (event) => {
    onProgress(JSON.parse((event as MessageEvent).data) as { stage: string; status: string; elapsed_ms?: number });
  });
  source.addEventListener("complete", () => {
    onComplete();
    source.close();
  });
  source.onerror = () => source.close();
  return source;
}

export function imageUrl(path: string) {
  return apiUrl(path);
}
