import { HelpCircle, Minus, Move, Plus, ScanSearch } from "lucide-react";
import * as Dialog from "@radix-ui/react-dialog";
import * as Slider from "@radix-ui/react-slider";
import * as Switch from "@radix-ui/react-switch";
import React from "react";
import { imageUrl, type ScreeningResponse } from "../api/client";
import { useScreenStore } from "../store";

type Props = {
  result: ScreeningResponse;
  activeReason?: string;
  onRegion: (id: number) => void;
};

const layerAliases: Record<string, string> = {
  forensics: "Forensics",
  layout: "Layout drift",
  ocr: "Field boxes",
  face: "Face",
};

export default function EvidenceViewer({ result, activeReason, onRegion }: Props) {
  const { selectedLayer, opacity, compare, viewerZoom, setLayer, setOpacity, setCompare, setZoom } = useScreenStore();
  const [loupe, setLoupe] = React.useState(false);
  const [loupePosition, setLoupePosition] = React.useState({ x: 50, y: 50 });
  const [pan, setPan] = React.useState({ x: 0, y: 0 });
  const viewerRef = React.useRef<HTMLDivElement>(null);
  const layer = result.layers.find((item) => item.module === selectedLayer);
  const onWheel = (event: React.WheelEvent) => { event.preventDefault(); setZoom(viewerZoom + (event.deltaY > 0 ? -0.1 : 0.1)); };
  const onMove = (event: React.MouseEvent) => {
    const bounds = viewerRef.current?.getBoundingClientRect();
    if (!bounds) return;
    setLoupePosition({ x: ((event.clientX - bounds.left) / bounds.width) * 100, y: ((event.clientY - bounds.top) / bounds.height) * 100 });
  };
  React.useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (event.key === "+") setZoom(viewerZoom + 0.1);
      if (event.key === "-") setZoom(viewerZoom - 0.1);
      if (event.key.toLowerCase() === "o") setLayer(selectedLayer ? "" : "forensics");
      if (event.key.toLowerCase() === "c") setCompare(!compare);
    };
    window.addEventListener("keydown", keydown);
    return () => window.removeEventListener("keydown", keydown);
  }, [compare, selectedLayer, setCompare, setLayer, setZoom, viewerZoom]);

  return (
    <section className="panel overflow-hidden rounded-lg" aria-labelledby="viewer-heading">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#303943] bg-[#12161C] px-4 py-3 text-white">
        <div>
          <p className="text-[13px] text-[#A4AFBD]">Evidence viewer</p>
          <h2 id="viewer-heading" className="mt-1 text-[17px] font-semibold">Inspect the original capture</h2>
        </div>
        <div className="flex items-center gap-1">
          <button className="instrument-button !border-[#39434F] !bg-[#1B222B] !text-white" onClick={() => setZoom(viewerZoom - .1)} aria-label="Zoom out"><Minus size={16} /></button>
          <span className="score min-w-12 text-center text-[13px]">{Math.round(viewerZoom * 100)}%</span>
          <button className="instrument-button !border-[#39434F] !bg-[#1B222B] !text-white" onClick={() => setZoom(viewerZoom + .1)} aria-label="Zoom in"><Plus size={16} /></button>
          <button className={`instrument-button !border-[#39434F] !bg-[#1B222B] !text-white ${loupe ? "!border-[#FCA50A]" : ""}`} onClick={() => setLoupe(!loupe)} aria-pressed={loupe}><ScanSearch size={16} /> Loupe</button>
          <Dialog.Root>
            <Dialog.Trigger className="instrument-button !border-[#39434F] !bg-[#1B222B] !text-white" aria-label="Keyboard shortcuts"><HelpCircle size={16} /></Dialog.Trigger>
            <Dialog.Portal><Dialog.Overlay className="fixed inset-0 z-40 bg-[#12161C]/70" /><Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[min(92vw,420px)] -translate-x-1/2 -translate-y-1/2 rounded-lg border border-[#D5D9DE] bg-white p-6 text-[#1B2330] shadow-xl">
              <Dialog.Title className="text-[22px] font-semibold">Viewer shortcuts</Dialog.Title>
              <Dialog.Description className="mt-2 text-[15px] text-[#5B6675]">Keep the image under inspection without reaching for the mouse.</Dialog.Description>
              <ul className="mt-5 grid gap-2 text-[14px]"><li><kbd>+</kbd> / <kbd>-</kbd> zoom</li><li><kbd>O</kbd> toggle overlay</li><li><kbd>C</kbd> compare original and overlay</li><li><kbd>N</kbd> / <kbd>P</kbd> next or previous region</li><li><kbd>Arrow keys</kbd> pan the image</li></ul>
              <Dialog.Close className="instrument-button mt-6">Close</Dialog.Close>
            </Dialog.Content></Dialog.Portal>
          </Dialog.Root>
        </div>
      </div>
      <div
        ref={viewerRef}
        className="viewer-grid relative flex min-h-[360px] items-center justify-center overflow-hidden p-6 sm:min-h-[470px]"
        onWheel={onWheel}
        onMouseMove={onMove}
        onKeyDown={(event) => {
          if (event.key === "ArrowLeft") setPan({ ...pan, x: pan.x - 12 });
          if (event.key === "ArrowRight") setPan({ ...pan, x: pan.x + 12 });
          if (event.key === "ArrowUp") setPan({ ...pan, y: pan.y - 12 });
          if (event.key === "ArrowDown") setPan({ ...pan, y: pan.y + 12 });
        }}
        tabIndex={0}
        aria-label="Document evidence viewer. Use the keyboard shortcuts dialog for controls."
      >
        <div className="relative max-h-full max-w-full" style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${viewerZoom})` }}>
          <img src={imageUrl(result.image.url)} alt="Uploaded identity document" className="block max-h-[58vh] max-w-full object-contain" />
          {layer && !compare && <img src={imageUrl(layer.url)} alt={`${layer.label} heat-map`} className="pointer-events-none absolute inset-0 h-full w-full object-contain" style={{ opacity }} />}
          {compare && layer && <div className="pointer-events-none absolute inset-0 overflow-hidden" style={{ width: "52%" }}><img src={imageUrl(layer.url)} alt={`${layer.label} comparison heat-map`} className="h-full w-full max-w-none object-contain" /></div>}
          {result.regions.map((region) => (
            <button key={region.id} className={`absolute flex h-6 w-6 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 text-[12px] font-bold ${activeReason ? "border-[#FCA50A] bg-[#B8761A] text-white" : "border-white bg-[#12161C] text-white"}`} style={{ left: `${(region.x + region.w / 2) * 100}%`, top: `${(region.y + region.h / 2) * 100}%` }} onClick={() => onRegion(region.id)} aria-label={`Region ${region.id}: ${region.label}`}>{region.id}</button>
          ))}
          {loupe && <div className="pointer-events-none absolute h-32 w-32 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#FCA50A] bg-[#12161C] bg-cover bg-no-repeat shadow-xl" style={{ left: `${loupePosition.x}%`, top: `${loupePosition.y}%`, backgroundImage: `url(${imageUrl(result.image.url)})`, backgroundPosition: `${loupePosition.x}% ${loupePosition.y}%`, backgroundSize: `${viewerZoom * 280}%` }} />}
        </div>
        <div className="absolute bottom-3 left-3 flex items-center gap-2 text-[13px] text-[#A4AFBD]"><Move size={15} /> Wheel to zoom · arrows to pan</div>
      </div>
      <div className="grid gap-4 bg-[#12161C] px-4 py-4 text-white sm:grid-cols-[1fr_auto]">
        <div>
          <div className="flex flex-wrap gap-2">
            {Object.entries(layerAliases).map(([name, label]) => {
              const available = result.layers.some((item) => item.module === name);
              return <button key={name} disabled={!available} className={`status-chip border-[#39434F] bg-[#1B222B] text-[#EDF1F4] disabled:opacity-40 ${selectedLayer === name ? "!border-[#FCA50A]" : ""}`} onClick={() => setLayer(selectedLayer === name ? "" : name)}>{label}</button>;
            })}
          </div>
          <div className="mt-3 flex items-center gap-3 text-[13px] text-[#A4AFBD]"><span>Heat-map opacity</span><Slider.Root className="relative flex h-5 w-36 touch-none items-center" value={[opacity]} max={1} step={.05} onValueChange={([value]) => setOpacity(value)} aria-label="Heat-map opacity"><Slider.Track className="relative h-1 grow rounded-full bg-[#39434F]"><Slider.Range className="absolute h-full rounded-full bg-[#FCA50A]" /></Slider.Track><Slider.Thumb className="block h-4 w-4 rounded-full border border-white bg-[#FCA50A]" /></Slider.Root><span className="score">{Math.round(opacity * 100)}%</span></div>
          <div className="mt-2 flex items-center gap-2 text-[12px] text-[#A4AFBD]"><span className="heat-legend h-2 w-32 rounded-full" aria-label="Heat-map legend from low to high suspicion" /><span>low</span><span className="ml-auto">high</span></div>
        </div>
        <label className="flex items-center gap-2 text-[13px] text-[#A4AFBD]"><Switch.Root checked={compare} onCheckedChange={setCompare} className="h-5 w-9 rounded-full bg-[#39434F] data-[state=checked]:bg-[#FCA50A]"><Switch.Thumb className="block h-4 w-4 translate-x-0.5 rounded-full bg-white transition-transform data-[state=checked]:translate-x-[18px]" /></Switch.Root> Compare overlay</label>
      </div>
    </section>
  );
}
