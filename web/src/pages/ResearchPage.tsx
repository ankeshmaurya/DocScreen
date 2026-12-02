import React from "react";
import { Download, ArrowLeft, CircleAlert, Info } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import {
  fetchExperiments,
  type ExperimentTable,
} from "../api/client";
import { basename, buildSpecs, summaryLines, type ChartSpec } from "../lib/researchViews";

type Props = { onBack: () => void };

const sections = [
  { id: "rq1", title: "Does the detector work, and is it better than what it replaced?", note: "Research question 1" },
  { id: "rq2", title: "Does it work on real photographs?", note: "Research question 2" },
  { id: "rq3", title: "Does it work on attacks and generators it was not trained on?", note: "Research question 3" },
  { id: "rq4", title: "Does the heat map point at the edit?", note: "Research question 4" },
] as const;

export default function ResearchPage({ onBack }: Props) {
  const query = useQuery({ queryKey: ["experiments"], queryFn: fetchExperiments });
  const tables = query.data?.tables ?? [];
  const { specs, leftover } = React.useMemo(() => buildSpecs(tables), [tables]);
  const summary = React.useMemo(() => summaryLines(tables), [tables]);
  return (
    <PageFrame title="Research results" onBack={onBack}>
      <p className="max-w-3xl text-[15px] leading-6 text-[#5B6675]">
        These charts and summaries are drawn from experiment files in the <code>results</code> folder. Nothing here is typed in by hand. Experiments use synthetic documents and contributor-captured mock cards only.
      </p>
      {query.isLoading && <StatePlate text="Loading results…" />}
      {query.isError && <StatePlate text="Results could not be loaded. Start the API and check that the results folder exists." error />}
      {!query.isLoading && !query.isError && (
        <>
          {tables.length > 0 && (
            <section className="panel mt-6 p-5" aria-labelledby="summary-heading">
              <h2 id="summary-heading" className="flex items-center gap-2 text-[18px] font-semibold"><Info size={18} /> What the results say</h2>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-[15px] leading-6">{summary.map((line) => <li key={line}>{line}</li>)}</ul>
            </section>
          )}
          {sections.map((section) => {
            const items = specs.filter((spec) => spec.rq === section.id);
            return (
              <section key={section.id} className="mt-8 border-t border-[#D5D9DE] pt-5" aria-labelledby={`${section.id}-heading`}>
                <p className="eyebrow">{section.note}</p>
                <h2 id={`${section.id}-heading`} className="text-[22px] font-semibold">{section.title}</h2>
                {section.id === "rq2" && (
                  <p className="mt-2 max-w-3xl border-l-4 border-[#B8761A] pl-3 text-[14px] leading-6 text-[#3B4553]">
                    No real photographed documents have been tested yet, so this question is still open. The chart below is only a stress test with stronger synthetic degradation. A protocol for collecting real test captures is in <code>docs/real_capture_protocol.md</code>.
                  </p>
                )}
                {items.length ? (
                  <div className="mt-4 grid gap-4 xl:grid-cols-2">{items.map((spec) => <ChartCard key={spec.id} spec={spec} />)}</div>
                ) : (
                  <StatePlate text="Not yet run. Run the matching experiment before drawing a conclusion." />
                )}
              </section>
            );
          })}
          {leftover.length > 0 && (
            <section className="mt-8 border-t border-[#D5D9DE] pt-5" aria-labelledby="other-heading">
              <h2 id="other-heading" className="text-[22px] font-semibold">Other result files</h2>
              <div className="mt-4 grid gap-4 xl:grid-cols-2">{leftover.map((table) => <PlainTable key={table.name} table={table} />)}</div>
            </section>
          )}
        </>
      )}
    </PageFrame>
  );
}

function ChartCard({ spec }: { spec: ChartSpec }) {
  const format = (value: number) => (spec.percent ? `${Math.round(value * 100)}%` : value.toFixed(2));
  const data = spec.categories.map((item) => ({ label: item.label, color: item.color, ...item.values }));
  const barSize = spec.series.length > 1 ? 16 : 26;
  const height = Math.max(190, data.length * (spec.series.length * (barSize + 4) + 22) + 70);
  const single = spec.series.length === 1;
  return (
    <article className="panel p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-[18px] font-semibold leading-6">{spec.title}</h3>
          <p className="mt-1 text-[14px] leading-5 text-[#5B6675]">{spec.question}</p>
        </div>
        <button className="instrument-button shrink-0" onClick={() => downloadTable(spec.table)} aria-label={`Download ${spec.title} as CSV`}>
          <Download size={15} /> <span className="hidden sm:inline">CSV</span>
        </button>
      </div>
      <p className="mt-3 border-l-4 border-[#1B2330] pl-3 text-[15px] font-medium leading-6">{spec.takeaway}</p>
      <div className="mt-4" style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 18, right: 44, bottom: 4, left: 4 }} barCategoryGap="22%">
            <CartesianGrid stroke="#E3E6EA" horizontal={false} />
            <XAxis type="number" domain={[0, 1]} tickFormatter={(value: number) => (spec.percent ? `${Math.round(value * 100)}%` : value.toFixed(1))} tick={{ fontSize: 12 }} />
            <YAxis type="category" dataKey="label" width={170} tick={{ fontSize: 12, fill: "#1B2330" }} interval={0} />
            <Tooltip formatter={(value: number) => format(value)} />
            {spec.reference && (
              <ReferenceLine x={spec.reference.value} stroke="#B42318" strokeDasharray="5 4" label={{ value: spec.reference.label, position: "top", fontSize: 11, fill: "#B42318" }} />
            )}
            {spec.series.map((series) => (
              <Bar key={series.key} dataKey={series.key} name={series.label} fill={series.color} barSize={barSize} radius={[0, 3, 3, 0]}>
                {single && data.map((row) => <Cell key={row.label} fill={row.color ?? series.color} />)}
                <LabelList dataKey={series.key} position="right" formatter={(value: number) => (typeof value === "number" ? format(value) : "")} style={{ fontSize: 12, fontWeight: 600, fill: "#1B2330" }} />
              </Bar>
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <Legend spec={spec} />
      <p className="mt-3 text-[13px] leading-5 text-[#5B6675]"><strong>How to read this.</strong> {spec.howToRead}</p>
      {spec.caveat && <p className="mt-1 text-[13px] leading-5 text-[#8A5A12]"><strong>Caution.</strong> {spec.caveat}</p>}
    </article>
  );
}

function Legend({ spec }: { spec: ChartSpec }) {
  const items = spec.legend ?? (spec.series.length > 1 ? spec.series.map((series) => ({ color: series.color, label: series.label })) : []);
  if (!items.length) return null;
  return (
    <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[13px]">
      {items.map((item) => <li key={item.label} className="flex items-center gap-1.5"><span className="inline-block h-3 w-3 rounded-sm" style={{ background: item.color }} aria-hidden="true" />{item.label}</li>)}
    </ul>
  );
}

function PlainTable({ table }: { table: ExperimentTable }) {
  const columns = table.columns.slice(0, 6);
  const show = (value: unknown) => {
    const parsed = Number(value);
    return value !== "" && value !== null && Number.isFinite(parsed) && !Number.isInteger(parsed) ? parsed.toFixed(3) : String(value ?? "");
  };
  const title = basename(table.name).replaceAll("_", " ");
  return (
    <article className="panel p-5">
      <div className="flex items-start justify-between gap-3">
        <h3 className="text-[18px] font-semibold capitalize">{title}</h3>
        <button className="instrument-button shrink-0" onClick={() => downloadTable(table)}><Download size={15} /> CSV</button>
      </div>
      {table.rows.length ? (
        <div className="mt-3 overflow-x-auto">
          <table className="w-full table-fixed text-left text-[13px]">
            <thead className="text-[#5B6675]">
              <tr>
                {columns.map((column) => (
                  <th key={column} className="px-2 py-1 font-medium [overflow-wrap:anywhere]">
                    {column.replaceAll("_", " ")}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {table.rows.slice(0, 12).map((row, index) => (
                <tr key={index} className="border-t border-[#E3E6EA]">
                  {columns.map((column) => (
                    <td
                      key={column}
                      className="px-2 py-1 align-top [overflow-wrap:anywhere]"
                      title={String(row[column] ?? "")}
                    >
                      {show(row[column])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <StatePlate text="This file has no rows yet." />
      )}
    </article>
  );
}

function downloadTable(table: ExperimentTable) {
  const csv = [table.columns.join(","), ...table.rows.map((row) => table.columns.map((column) => JSON.stringify(row[column] ?? "")).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${basename(table.name)}.csv`;
  anchor.click();
  URL.revokeObjectURL(url);
}

function StatePlate({ text, error = false }: { text: string; error?: boolean }) {
  return <div className={`mt-4 flex items-start gap-2 border border-dashed p-4 text-[14px] ${error ? "border-[#B42318] text-[#B42318]" : "border-[#D5D9DE] text-[#5B6675]"}`}><CircleAlert size={16} className="mt-0.5 shrink-0" />{text}</div>;
}

function PageFrame({ title, onBack, children }: { title: string; onBack: () => void; children: React.ReactNode }) {
  return <div className="bench min-h-screen"><header className="border-b border-[#D5D9DE] bg-[var(--plate,#fff)]"><div className="mx-auto flex max-w-[1180px] items-center gap-3 px-4 py-4"><button className="instrument-button" onClick={onBack}><ArrowLeft size={16} /> Back to bench</button><h1 className="text-[22px] font-semibold">{title}</h1></div></header><main className="mx-auto max-w-[1180px] px-4 py-8">{children}</main></div>;
}
