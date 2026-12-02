import { ChevronRight, MapPin } from "lucide-react";
import type { ScreeningResponse } from "../api/client";

export default function ReasonsList({ result, activeReason, onReason }: { result: ScreeningResponse; activeReason?: string; onReason: (id: string) => void }) {
  return (
    <section aria-labelledby="reasons-heading">
      <div className="mb-3 flex items-center justify-between"><h2 id="reasons-heading" className="text-[17px] font-semibold">Reasons</h2><span className="eyebrow">{result.reasons.length} signals</span></div>
      <ol className="grid gap-2">
        {result.reasons.length ? result.reasons.map((reason) => (
          <li key={reason.id}>
            <button className={`group flex w-full items-start gap-3 border-l-2 px-3 py-2 text-left ${activeReason === reason.id ? "border-[#B8761A] bg-[#FFF8EC]" : "border-[#D5D9DE] hover:border-[#5B6675]"}`} onClick={() => onReason(reason.id)}>
              <span className={`mt-0.5 h-2.5 w-2.5 shrink-0 rounded-full ${reason.severity === "high" ? "bg-[#B42318]" : reason.severity === "medium" ? "bg-[#B8761A]" : "bg-[#3E5C8A]"}`} aria-label={`${reason.severity} severity`} />
              <span className="min-w-0 flex-1"><span className="block text-[14px] leading-5">{reason.text}</span><span className="mt-1 flex flex-wrap items-center gap-2 text-[12px] text-[#5B6675]"><span>{reason.module}</span>{reason.region_ids.map((id) => <span key={id} className="inline-flex items-center gap-0.5"><MapPin size={11} /> region {id}</span>)}</span></span>
              <ChevronRight size={16} className="mt-1 shrink-0 text-[#9AA4B0] transition-transform group-hover:translate-x-0.5" />
            </button>
          </li>
        )) : <li className="border border-dashed border-[#D5D9DE] p-4 text-[14px] text-[#5B6675]">No specific anomaly reasons were produced. Review the module availability and image quality before deciding.</li>}
      </ol>
    </section>
  );
}
