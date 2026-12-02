import React from "react";
import { ArrowLeft, CircleAlert, Cpu } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { fetchModels, type ModelCard } from "../api/client";

export default function ModelsPage({ onBack }: { onBack: () => void }) {
  const query = useQuery({ queryKey: ["models"], queryFn: fetchModels });
  return (
    <PageFrame title="Models" onBack={onBack}>
      <p className="max-w-3xl text-[15px] leading-6 text-[#5B6675]">
        Model cards show provenance, licence restrictions, and local verification
        status before a reviewer relies on a signal. Non-commercial research weights
        are clearly marked.
      </p>
      {query.isLoading && <Notice text="Loading model cards…" />}
      {query.isError && (
        <Notice text="Model cards could not be loaded. Check that the API server is running." error />
      )}
      {query.data && (
        <div className="mt-6 grid gap-4 md:grid-cols-2">
          {query.data.models.map((model) => (
            <ModelCardView key={model.model} model={model} />
          ))}
        </div>
      )}
    </PageFrame>
  );
}

function ModelCardView({ model }: { model: ModelCard }) {
  const license = model.license.replace(/\*\*/g, "").replace(/`/g, "");
  const restricted = /non.?commercial|research only/i.test(license);
  const ready = model.status === "ok";
  return (
    <article className="panel p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-[17px] font-semibold">{model.model}</h2>
          <p className="mt-1 text-[15px] leading-5 text-[#5B6675]">{model.use}</p>
        </div>
        <Cpu size={20} className="text-[#3E5C8A]" />
      </div>
      <dl className="mt-5 grid gap-3 text-[14px]">
        <CardField
          label="Runtime status"
          value={model.status ?? "not run — run scripts/verify_pretrained.py"}
          valueClass={`break-words [overflow-wrap:anywhere] ${ready ? "font-semibold text-[#18794E]" : "font-semibold text-[#B54708]"}`}
        />
        <CardField
          label="Licence"
          value={`${license}${restricted ? " — non-commercial weights" : ""}`}
          valueClass={`break-words [overflow-wrap:anywhere] ${restricted ? "font-semibold text-[#B42318]" : "text-[#5B6675]"}`}
        />
        <CardField label="Weights" value={model.weights} valueClass="break-words text-[#5B6675]" />
        <CardField
          label="Model size"
          value={model.size ?? "Not recorded in the model card"}
          valueClass="text-[#5B6675]"
        />
        <CardField
          label="CPU time per image"
          value={model.cpu_time ?? "Not benchmarked"}
          valueClass="text-[#5B6675]"
        />
        <CardField
          label="Known limits"
          value={
            model.limits ??
            "Optional pretrained evidence may be unavailable; this signal assists review and is not legal proof."
          }
          valueClass="text-[#5B6675]"
        />
      </dl>
    </article>
  );
}

function CardField({
  label,
  value,
  valueClass,
}: {
  label: string;
  value: string;
  valueClass: string;
}) {
  return (
    <div>
      <dt className="font-semibold">{label}</dt>
      <dd className={valueClass}>{value}</dd>
    </div>
  );
}

function Notice({ text, error = false }: { text: string; error?: boolean }) {
  return (
    <div
      className={`mt-6 flex items-center gap-2 border border-dashed p-4 text-[14px] ${
        error ? "border-[#B42318] text-[#B42318]" : "border-[#D5D9DE] text-[#5B6675]"
      }`}
    >
      <CircleAlert size={16} />
      {text}
    </div>
  );
}

function PageFrame({
  title,
  onBack,
  children,
}: {
  title: string;
  onBack: () => void;
  children: React.ReactNode;
}) {
  return (
    <div className="bench min-h-screen">
      <header className="border-b border-[#D5D9DE] bg-[var(--plate,#fff)]">
        <div className="mx-auto flex max-w-[1180px] items-center gap-3 px-4 py-4">
          <button className="instrument-button" onClick={onBack}>
            <ArrowLeft size={16} /> Back to bench
          </button>
          <h1 className="text-[22px] font-semibold">{title}</h1>
        </div>
      </header>
      <main className="mx-auto max-w-[1180px] px-4 py-8">{children}</main>
    </div>
  );
}
