import React from "react";
import { Eye, EyeOff, Check, AlertTriangle, CircleDashed, X } from "lucide-react";
import type { ScreeningResponse } from "../api/client";

const LABELS: Record<string, string> = {
  name: "Name",
  father_name: "Father's name",
  dob: "Date of birth",
  yob: "Year of birth",
  gender: "Gender",
  document_number: "Document number",
  expiry: "Expiry",
  address: "Address",
  age: "Age",
};

type Status = "ok" | "warning" | "failed" | "unchecked";

export default function FieldsTable({ result }: { result: ScreeningResponse }) {
  const [revealed, setRevealed] = React.useState(() => localStorage.getItem("docscreen-mask-pii") === "false");
  const read = result.fields.filter((field) => field.value);
  const unread = result.fields.length - read.length;
  return (
    <section className="border-t border-[#D5D9DE] pt-4" aria-labelledby="fields-heading">
      <div className="mb-2 flex items-start justify-between gap-3">
        <div>
          <h2 id="fields-heading" className="text-[17px] font-semibold">Extracted fields</h2>
          <p className="mt-1 text-[13px] text-[#5B6675]">{read.length} of {result.fields.length} fields were read. Document numbers are masked by default.</p>
        </div>
        <button className="instrument-button shrink-0" onClick={() => setRevealed(!revealed)}>
          {revealed ? <EyeOff size={15} /> : <Eye size={15} />} {revealed ? "Mask values" : "Reveal values"}
        </button>
      </div>
      <p className="mb-3 text-[12px] leading-5 text-[#5B6675]">
        Values are read by OCR, which makes mistakes on small or blurry images. Compare each value with the image.
        {unread > 0 ? ` ${unread} field${unread === 1 ? " was" : "s were"} not found; that is not a sign of forgery.` : ""}
      </p>
      <ul className="divide-y divide-[#E3E6EA] border border-[#D5D9DE]">
        {result.fields.map((field) => {
          const value = revealed ? field.value : field.masked_value;
          const rows = field.status === "unchecked" ? [] : field.checks.filter((check) => check.rule !== "Read from the document");
          return (
            <li key={field.name} className="px-3 py-2.5">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="text-[12px] text-[#5B6675]">{LABELS[field.name] ?? field.name.replaceAll("_", " ")}</p>
                  <p className="score mt-0.5 break-words text-[15px] font-medium">{value ?? <span className="font-normal text-[#9AA4B0]">Not read</span>}</p>
                </div>
                <StatusChip status={field.status} />
              </div>
              {field.status === "unchecked" ? (
                <p className="mt-1 text-[12px] leading-5 text-[#5B6675]">{field.checks[0]?.detail}</p>
              ) : (
                <ul className="mt-1 space-y-0.5">
                  {rows.map((check) => (
                    <li key={check.rule} className={`flex items-start gap-1.5 text-[12px] leading-5 ${check.passed ? "text-[#1E7B5A]" : "text-[#B42318]"}`}>
                      {check.passed ? <Check size={13} className="mt-0.5 shrink-0" /> : <X size={13} className="mt-0.5 shrink-0" />}
                      <span><span className="font-medium">{check.rule}:</span> {check.detail}</span>
                    </li>
                  ))}
                  {!rows.length ? <li className="text-[12px] leading-5 text-[#5B6675]">Read from the image; no rule applies to this field.</li> : null}
                </ul>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function StatusChip({ status }: { status: Status }) {
  const values = {
    ok: { label: "Read", Icon: Check, cls: "bg-[#E4F2EB] text-[#1E7B5A]" },
    warning: { label: "Check", Icon: AlertTriangle, cls: "bg-[#FBF0DC] text-[#8A5A12]" },
    failed: { label: "Failed", Icon: X, cls: "bg-[#FBE4E1] text-[#B42318]" },
    unchecked: { label: "Not read", Icon: CircleDashed, cls: "bg-[#EEF0F2] text-[#5B6675]" },
  } as const;
  const { label, Icon, cls } = values[status];
  return <span className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[12px] font-semibold ${cls}`}><Icon size={13} /> {label}</span>;
}
