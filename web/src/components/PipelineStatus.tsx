import { Check, Circle, LoaderCircle } from "lucide-react";
import type { Stage } from "../store";

export default function PipelineStatus({ stages }: { stages: Stage[] }) {
  return (
    <section className="panel p-4" aria-labelledby="pipeline-heading">
      <div className="mb-3 flex items-center justify-between">
        <h2 id="pipeline-heading" className="text-[17px] font-semibold">Pipeline progress</h2>
        <span className="eyebrow">{stages.filter((stage) => stage.status === "done").length}/{stages.length} done</span>
      </div>
      <ol className="grid gap-2 sm:grid-cols-2">
        {stages.map((stage) => (
          <li key={stage.name} className="flex items-center justify-between gap-3 text-[14px]">
            <span className="flex items-center gap-2 capitalize">
              {stage.status === "done" ? <Check size={16} className="text-[#1E7B5A]" /> : stage.status === "running" ? <LoaderCircle size={16} className="animate-spin text-[#3E5C8A]" /> : <Circle size={16} className="text-[#9AA4B0]" />}
              {stage.name}
            </span>
            {stage.elapsed !== undefined && <span className="score text-[13px] text-[#5B6675]">{stage.elapsed.toFixed(0)} ms</span>}
          </li>
        ))}
      </ol>
    </section>
  );
}
