import { AlertTriangle, CheckCircle2, Info, RotateCcw, ShieldAlert } from "lucide-react";
import * as Tooltip from "@radix-ui/react-tooltip";
import type { ScreeningResponse } from "../api/client";
import { coverageSummary, explain } from "../lib/explain";

const verdicts = {
  GENUINE_LIKELY: { text: "No strong sign of editing", icon: CheckCircle2, colour: "#1E7B5A" },
  SUSPICIOUS: { text: "Needs a closer look", icon: AlertTriangle, colour: "#B8761A" },
  LIKELY_MANIPULATED: { text: "Likely manipulated", icon: ShieldAlert, colour: "#B42318" },
  RECAPTURE_NEEDED: { text: "Retake the photo", icon: RotateCcw, colour: "#3E5C8A" },
  INSUFFICIENT_EVIDENCE: { text: "Not enough evidence", icon: Info, colour: "#3E5C8A" },
} as const;

const toneBorder = { good: "#1E7B5A", warn: "#B8761A", bad: "#B42318", info: "#3E5C8A" } as const;

export default function VerdictPanel({ result }: { result: ScreeningResponse }) {
  const verdict = verdicts[result.verdict];
  const Icon = verdict.icon;
  const explanation = explain(result);
  const coverage = coverageSummary(result);
  const showScale = result.verdict !== "RECAPTURE_NEEDED" && result.verdict !== "INSUFFICIENT_EVIDENCE";
  return (
    <section className="panel p-5" aria-labelledby="verdict-heading">
      <p className="eyebrow">Reviewer signal</p>
      <div className="mt-2 flex items-center gap-3" style={{ color: verdict.colour }}>
        <Icon size={28} strokeWidth={1.8} aria-hidden="true" />
        <h1 id="verdict-heading" className="text-[22px] font-semibold">{verdict.text}</h1>
      </div>

      <div className="mt-4 border-l-4 pl-3" style={{ borderColor: toneBorder[explanation.tone] }} role="status">
        <p className="text-[15px] font-semibold leading-6">{explanation.headline}</p>
        <p className="mt-1 text-[14px] leading-6 text-[#3B4553]">{explanation.body}</p>
        <p className="mt-3 text-[13px] font-semibold text-[#5B6675]">{result.verdict === "RECAPTURE_NEEDED" ? "How to fix it" : "What to do next"}</p>
        <ul className="mt-1 list-disc space-y-1 pl-5 text-[14px] leading-5 text-[#3B4553]">
          {explanation.next.map((line) => <li key={line}>{line}</li>)}
        </ul>
      </div>

      {showScale ? <RiskScale result={result} /> : null}

      <div className="mt-4 grid gap-2 border-t border-[#D5D9DE] pt-3 text-[13px]">
        <div className="flex items-start justify-between gap-3">
          <span className="text-[#5B6675]">Checks that produced evidence</span>
          <span className="score font-semibold">{coverage.ran} of {coverage.total}</span>
        </div>
        {coverage.missing.length ? <p className="text-[12px] leading-5 text-[#5B6675]">Not checked: {coverage.missing.join(", ")}. Missing checks lower confidence; they never raise or lower the risk score.</p> : null}
        <div className="flex items-center justify-between">
          <span className="text-[#5B6675]">Evidence coverage</span>
          <span className="score font-semibold">{(result.evidence_coverage * 100).toFixed(0)}%</span>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-[#5B6675]">Confidence</span>
          <Tooltip.Provider>
            <Tooltip.Root>
              <Tooltip.Trigger className="score inline-flex items-center gap-1 font-semibold"><Info size={15} /> {result.confidence.toFixed(2)}</Tooltip.Trigger>
              <Tooltip.Portal><Tooltip.Content className="z-30 max-w-56 rounded bg-[#1B2330] p-2 text-[13px] text-white">Confidence describes how much usable evidence the pipeline had. It is not a probability that the document is genuine.<Tooltip.Arrow /></Tooltip.Content></Tooltip.Portal>
            </Tooltip.Root>
          </Tooltip.Provider>
        </div>
      </div>
      <p className="mt-4 rounded bg-[#F4F6F7] p-3 text-[12px] leading-5 text-[#5B6675]">
        <strong>Limits.</strong> This tool looks for signs of digital editing. It cannot confirm that a document is original, and it cannot reliably detect a good photocopy, reprint, or dummy copy. Decision support, not proof of forgery.
      </p>
    </section>
  );
}

function RiskScale({ result }: { result: ScreeningResponse }) {
  const review = result.thresholds?.review ?? 0.5;
  const reject = result.thresholds?.reject ?? 0.8;
  const [low, high] = result.risk_interval;
  const pct = (value: number) => `${Math.min(1, Math.max(0, value)) * 100}%`;
  return (
    <div className="mt-5" aria-label={`Risk ${result.risk_score.toFixed(2)} on a scale from 0 to 1. Review above ${review.toFixed(2)}, high above ${reject.toFixed(2)}.`} role="img">
      <div className="flex items-end justify-between">
        <span className="text-[13px] text-[#5B6675]">Risk score</span>
        <span className="score text-[20px] font-semibold">{result.risk_score.toFixed(2)}</span>
      </div>
      <div className="relative mt-5 h-3">
        <div className="absolute inset-0 flex overflow-hidden rounded-sm">
          <div style={{ width: pct(review), background: "#CFE7DC" }} />
          <div style={{ width: `${(Math.min(1, reject) - review) * 100}%`, background: "#F3DFBC" }} />
          <div style={{ flex: 1, background: "#F0C9C4" }} />
        </div>
        <div className="absolute -top-1 -bottom-1 rounded-sm border-2 border-[#1B2330]/50" style={{ left: pct(low), width: `${Math.max(0.01, high - low) * 100}%` }} />
        <div className="absolute -top-3 -bottom-1 w-0.5 bg-[#1B2330]" style={{ left: pct(result.risk_score) }}>
          <span className="absolute -top-0.5 left-1/2 h-0 w-0 -translate-x-1/2 -translate-y-full border-x-[5px] border-t-[6px] border-x-transparent border-t-[#1B2330]" />
        </div>
      </div>
      <div className="relative mt-1 h-8 text-[11px] text-[#5B6675]">
        <span className="absolute left-0">0 Low</span>
        <span className="absolute -translate-x-1/2 text-center" style={{ left: pct(review) }}>{review.toFixed(2)}<br />Review</span>
        <span className="absolute -translate-x-1/2 text-center" style={{ left: pct(reject) }}>{reject.toFixed(2)}<br />High</span>
        <span className="absolute right-0">1</span>
      </div>
      <p className="mt-1 text-[12px] leading-5 text-[#5B6675]">The outlined box is an indicative range of {low.toFixed(2)} to {high.toFixed(2)} (the score plus or minus 0.10), not a statistical interval. The review and high lines were chosen on synthetic validation documents.</p>
    </div>
  );
}
