import React from "react";
import { CheckCircle2, Flag, ShieldX } from "lucide-react";
import { useScreenStore, type ReviewerDecision } from "../store";

export default function ReviewerDecision({ resultId }: { resultId: string }) {
  const { decision, note, setDecision, setNote } = useScreenStore();
  React.useEffect(() => {
    const saved = localStorage.getItem(`docscreen-decision-${resultId}`);
    if (!saved) {
      setDecision(undefined);
      setNote("");
      return;
    }
    const value = JSON.parse(saved) as { decision?: ReviewerDecision; note?: string };
    setDecision(value.decision);
    setNote(value.note ?? "");
  }, [resultId, setDecision, setNote]);
  const choose = (value: ReviewerDecision) => { setDecision(value); localStorage.setItem(`docscreen-decision-${resultId}`, JSON.stringify({ decision: value, note })); };
  const save = () => localStorage.setItem(`docscreen-decision-${resultId}`, JSON.stringify({ decision, note }));
  return <section className="border-t border-[#D5D9DE] pt-4" aria-labelledby="decision-heading">
    <div><h2 id="decision-heading" className="text-[17px] font-semibold">Reviewer decision</h2><p className="mt-1 text-[13px] text-[#5B6675]">You decide what happens next. This note is saved on this device.</p></div>
    <div className="mt-3 grid grid-cols-3 gap-2">
      {([["accept", "Accept", CheckCircle2, "text-[#1E7B5A]"], ["escalate", "Escalate", Flag, "text-[#B8761A]"], ["reject", "Reject", ShieldX, "text-[#B42318]"]] as const).map(([value, label, Icon, colour]) => <button key={value} className={`flex flex-col items-center gap-1 border p-2 text-[13px] ${decision === value ? "border-[#1B2330] bg-[#F4F6F7]" : "border-[#D5D9DE]"}`} onClick={() => choose(value)}><Icon size={18} className={colour} />{label}</button>)}
    </div>
    <textarea className="mt-3 min-h-20 w-full resize-y border border-[#D5D9DE] bg-transparent p-3 text-[14px]" value={note} onChange={(event) => setNote(event.target.value)} onBlur={save} placeholder="Optional reviewer note" aria-label="Reviewer note" />
  </section>;
}
