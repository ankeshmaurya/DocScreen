import { create } from "zustand";
import type { ScreeningResponse } from "./api/client";

export type Theme = "light" | "dark" | "contrast";
export type ReviewerDecision = "accept" | "escalate" | "reject";
export type Stage = { name: string; status: "waiting" | "running" | "done"; elapsed?: number };

type Store = {
  result: ScreeningResponse | null;
  selectedLayer: string;
  opacity: number;
  compare: boolean;
  viewerZoom: number;
  theme: Theme;
  decision?: ReviewerDecision;
  note: string;
  stages: Stage[];
  setResult: (result: ScreeningResponse | null) => void;
  setLayer: (layer: string) => void;
  setOpacity: (opacity: number) => void;
  setCompare: (compare: boolean) => void;
  setZoom: (zoom: number) => void;
  setTheme: (theme: Theme) => void;
  setDecision: (decision?: ReviewerDecision) => void;
  setNote: (note: string) => void;
  setStages: (stages: Stage[] | ((current: Stage[]) => Stage[])) => void;
};

export const PIPELINE_STAGES = ["preprocessing", "quality", "ocr", "forensics", "layout", "face", "fusion"];

export const useScreenStore = create<Store>((set) => ({
  result: null,
  selectedLayer: "forensics",
  opacity: 0.62,
  compare: false,
  viewerZoom: 1,
  theme: "light",
  note: "",
  stages: PIPELINE_STAGES.map((name) => ({ name, status: "waiting" })),
  setResult: (result) => set({ result }),
  setLayer: (selectedLayer) => set({ selectedLayer }),
  setOpacity: (opacity) => set({ opacity }),
  setCompare: (compare) => set({ compare }),
  setZoom: (viewerZoom) => set({ viewerZoom: Math.max(0.65, Math.min(3, viewerZoom)) }),
  setTheme: (theme) => set({ theme }),
  setDecision: (decision) => set({ decision }),
  setNote: (note) => set({ note }),
  setStages: (stages) => set((state) => ({ stages: typeof stages === "function" ? stages(state.stages) : stages })),
}));
