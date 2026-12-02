import React from "react";
import { CheckCircle2, CircleOff, ChevronDown } from "lucide-react";
import * as Collapsible from "@radix-ui/react-collapsible";
import type { ScreeningResponse } from "../api/client";

export default function ModuleBreakdown({ result }: { result: ScreeningResponse }) {
  const [open, setOpen] = React.useState(false);
  return (
    <Collapsible.Root open={open} onOpenChange={setOpen} className="border-t border-[#D5D9DE] pt-4">
      <Collapsible.Trigger className="flex w-full items-center justify-between text-left">
        <span><span className="block text-[17px] font-semibold">Module breakdown</span><span className="mt-1 block text-[13px] text-[#5B6675]">Independent evidence returned by the pipeline</span></span>
        <ChevronDown size={18} className={`transition-transform ${open ? "rotate-180" : ""}`} />
      </Collapsible.Trigger>
      <Collapsible.Content className="mt-3 grid gap-2">
        {result.modules.map((module) => (
          <div key={module.name} className="border border-[#D5D9DE] p-3">
            <div className="flex items-start gap-2">
              {module.status === "ran" ? <CheckCircle2 size={17} className="mt-0.5 text-[#1E7B5A]" /> : <CircleOff size={17} className="mt-0.5 text-[#5B6675]" />}
              <div className="min-w-0 flex-1">
                <div className="flex justify-between gap-3">
                  <span className="text-[14px] font-semibold">{module.label}</span>
                  {module.status === "ran" && module.score != null && <span className="score text-[13px] font-semibold">{module.score.toFixed(2)}</span>}
                </div>
                <p className="mt-1 text-[13px] text-[#5B6675]">
                  {module.status === "ran"
                    ? `${module.reasons.length} reason${module.reasons.length === 1 ? "" : "s"} · confidence ${module.confidence.toFixed(2)}`
                    : `${module.status === "not_applicable" ? "Not applicable" : "Not checked"}: ${module.unavailable_reason ?? module.reasons[0] ?? "No reason provided"}`}
                </p>
              </div>
            </div>
          </div>
        ))}
        <details className="border border-[#D5D9DE] p-3 text-[14px]"><summary className="cursor-pointer font-semibold">Why this verdict</summary><p className="mt-2 leading-5 text-[#5B6675]">The pipeline combines independent quality, OCR, forensic, layout, code, face, metadata, and presentation signals. Missing modules are not treated as positive evidence; confidence reflects the usable evidence that was available.</p></details>
      </Collapsible.Content>
    </Collapsible.Root>
  );
}

