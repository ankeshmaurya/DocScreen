import type { ExperimentTable } from "../api/client";

export type Series = { key: string; label: string; color: string };
export type Category = { label: string; values: Record<string, number | null>; color?: string };
export type ChartSpec = {
  id: string;
  rq: "rq1" | "rq2" | "rq3" | "rq4";
  title: string;
  question: string;
  takeaway: string;
  howToRead: string;
  caveat?: string;
  categories: Category[];
  series: Series[];
  percent?: boolean;
  reference?: { value: number; label: string };
  legend?: { color: string; label: string }[];
  table: ExperimentTable;
};

const INK = "#1B2330";
const BLUE = "#3E5C8A";
const AMBER = "#B8761A";
const GREEN = "#1E7B5A";
const RED = "#B42318";
const GREY = "#9AA4B0";

const ATTACKS: Record<string, string> = {
  text_replace: "Text replaced",
  photo_replace: "Photo replaced",
  copy_move: "Copy-move",
  splice: "Splice",
  inpaint_classical: "Classical inpainting",
  ai_edit: "Generative AI edit",
};
const DOCS: Record<string, string> = { aadhaar: "Aadhaar", pan: "PAN", passport: "Passport", driving_licence: "Driving licence" };

export const basename = (name: string) => (name.split(/[\\/]/).pop() ?? name).replace(/\.csv$/i, "");
const num = (value: unknown): number | null => {
  const parsed = Number(value);
  return value === null || value === "" || !Number.isFinite(parsed) ? null : parsed;
};
const two = (value: number | null) => (value === null ? "n/a" : value.toFixed(2));
const pct = (value: number | null) => (value === null ? "n/a" : `${Math.round(value * 100)}%`);
const label = (map: Record<string, string>, key: unknown) => map[String(key)] ?? String(key).replaceAll("_", " ");

type Finder = (name: string) => ExperimentTable | undefined;

function extremes(categories: Category[], key: string) {
  const valid = categories.filter((item) => item.values[key] !== null);
  const sorted = [...valid].sort((a, b) => (b.values[key] as number) - (a.values[key] as number));
  return { best: sorted[0], worst: sorted[sorted.length - 1] };
}

type Builder = (table: ExperimentTable, find: Finder) => ChartSpec | null;

const builders: Record<string, Builder> = {
  comparison_in_distribution_vs_baselines: (table) => {
    const row = table.rows[0];
    if (!row) return null;
    const categories: Category[] = [
      { label: "Learned detector (this project)", values: { auroc: num(row.image_auroc) }, color: INK },
      { label: "Classical forensics (replaced)", values: { auroc: num(row.baseline_classical_auroc) }, color: GREY },
      { label: "Placeholder check (replaced)", values: { auroc: num(row.baseline_legacy_auroc) }, color: GREY },
    ];
    return {
      id: "in-dist", rq: "rq1", table, categories,
      series: [{ key: "auroc", label: "AUROC", color: INK }],
      reference: { value: 0.5, label: "Guessing (0.50)" },
      title: "The new detector against the checks it replaced",
      question: "How well does each method tell tampered documents from genuine ones?",
      takeaway: `The learned detector scores ${two(categories[0].values.auroc)}. The classical check scored ${two(categories[1].values.auroc)} and the placeholder ${two(categories[2].values.auroc)}, which is no better than guessing.`,
      howToRead: "AUROC is the chance that a tampered document gets a higher score than a genuine one. 1.00 is perfect and 0.50 is guessing. Longer bar is better.",
      caveat: "Synthetic documents only. A score of 0.75 is a weak detector.",
    };
  },
  comparison_per_attack_vs_baselines: (table) => {
    const categories = table.rows.map((row) => ({
      label: label(ATTACKS, row.scope),
      values: { learned: num(row.image_auroc), classical: num(row.baseline_classical_auroc) },
    }));
    const { best, worst } = extremes(categories, "learned");
    if (!best) return null;
    return {
      id: "per-attack", rq: "rq1", table, categories,
      series: [
        { key: "learned", label: "Learned detector", color: INK },
        { key: "classical", label: "Classical forensics", color: GREY },
      ],
      reference: { value: 0.5, label: "Guessing (0.50)" },
      title: "Which kinds of tampering does it detect?",
      question: "Detection quality for each type of edit, in documents the detector was trained on.",
      takeaway: `Best on ${best.label.toLowerCase()} (${two(best.values.learned)}). Weakest on ${worst.label.toLowerCase()} (${two(worst.values.learned)}), which is close to guessing.`,
      howToRead: "Each group is one type of edit. Longer bar is better; bars at the dashed line are no better than guessing.",
      caveat: "Synthetic documents only.",
    };
  },
  comparison_fused_pipeline_operating_point: (table) => operatingPoint(table, "flagged_for_review_or_worse", "full pipeline", "full-pipeline"),
  "comparison_operating_point_at_0.5": (table) => operatingPoint(table, "flagged_at_0.5", "detector alone", "detector-alone"),
  domain_shift_synthetic_capture_stress_test: (table, find) => {
    const row = table.rows[0];
    const base = find("comparison_in_distribution_vs_baselines")?.rows[0];
    if (!row) return null;
    const categories: Category[] = [
      ...(base ? [{ label: "Normal synthetic capture", values: { auroc: num(base.image_auroc) }, color: INK }] : []),
      { label: "Much stronger blur, noise, JPEG, tilt", values: { auroc: num(row.image_auroc) }, color: AMBER },
    ];
    return {
      id: "shift", rq: "rq2", table, categories,
      series: [{ key: "auroc", label: "AUROC", color: INK }],
      reference: { value: 0.5, label: "Guessing (0.50)" },
      title: "What happens when image quality gets worse?",
      question: "A stress test with heavier synthetic degradation, used as a stand-in until real captures are tested.",
      takeaway: `Detection falls to ${two(num(row.image_auroc))}, close to guessing, when captures are much noisier.`,
      howToRead: "Same test documents, captured with stronger simulated blur, noise, JPEG compression and tilt. Longer bar is better.",
      caveat: "This is NOT a real-capture test. No real photographed documents have been evaluated yet.",
    };
  },
  unseen_attack_leave_one_out: (table) => unseen(table, "held_out_attack", ATTACKS, "attack", "a type of edit it never saw in training", "Never seen in training"),
  unseen_document_type_leave_one_out: (table) => unseen(table, "held_out_doc_type", DOCS, "document", "a document type it never saw in training", "Never seen in training"),
  localization_pixel_pointing_iou: (table) => {
    const categories = table.rows.map((row) => ({
      label: label(ATTACKS, row.attack_type),
      values: { pixel: num(row.pixel_auroc), point: num(row.pointing_game), iou: num(row["mean_iou_at_0.5"]) },
    }));
    if (!categories.length) return null;
    return {
      id: "local", rq: "rq4", table, categories,
      series: [
        { key: "pixel", label: "Pixel AUROC", color: INK },
        { key: "point", label: "Hot spot lands on the edit", color: BLUE },
        { key: "iou", label: "Area overlap (IoU)", color: AMBER },
      ],
      title: "Does the heat map point at the edited area?",
      question: "How well the highlighted region matches the true edited region.",
      takeaway: "Localization values are measured for each attack in this result file.",
      howToRead: "Pixel AUROC and the hot-spot score: longer is better. Overlap (IoU) is strict, so low values are normal for coarse heat maps.",
      caveat: "Measured only on tampered images, so it is optimistic. The detector also reacts to photo areas of genuine cards.",
    };
  },
  ai_edit_detection_metrics: (table) => {
    const rows = table.rows.filter((row) => row.status === "completed");
    const categories = rows.map((row) => ({
      label: `${String(row.model)}: ${String(row.evaluation_set).replaceAll("_", " ")}`,
      values: { auroc: num(row.auroc) },
    }));
    const primary = rows.find(
      (row) =>
        row.model === "patch-rf-generator-A" &&
        row.evaluation_set === "generator_A_test",
    );
    if (!categories.length || !primary) return null;
    return {
      id: "ai-edit-detection",
      rq: "rq3",
      table,
      categories,
      series: [{ key: "auroc", label: "AUROC", color: INK }],
      title: "Can the detector identify generative edits?",
      question: "Generator-A training, held-out generator-B tests, and synthetic degradation robustness.",
      takeaway: `Generator-A test: AUROC ${two(num(primary.auroc))} (95% CI ${two(num(primary.auroc_ci_low))}–${two(num(primary.auroc_ci_high))}); TPR ${pct(num(primary.tpr_at_5pct_fpr))}, pixel AUROC ${two(num(primary.pixel_auroc))}, pointing game ${pct(num(primary.pointing_game))}, IoU ${two(num(primary.iou_at_0_5))}; ${String(primary.n_source_documents)} source documents.`,
      howToRead: "Each bar is an AUROC from the experiment CSV; larger values indicate stronger ranking. Download the CSV for every metric's source-document confidence interval and sample counts.",
      caveat: "Procedural mock documents only. Classical OpenCV inpainting is a separate attack class. Read the CSV for TPR, pixel AUROC, pointing game, IoU, and all confidence intervals.",
    };
  },
};

function operatingPoint(table: ExperimentTable, column: string, who: string, id: string): ChartSpec | null {
  const categories = table.rows.map((row) => {
    const genuine = String(row.scope).startsWith("genuine");
    return {
      label: genuine ? "Genuine documents (false alarms)" : label(ATTACKS, row.scope),
      values: { rate: num(row[column]) },
      color: genuine ? RED : GREEN,
    };
  });
  const genuine = categories.find((item) => item.label.startsWith("Genuine"));
  const attacks = categories.filter((item) => !item.label.startsWith("Genuine"));
  if (!genuine || !attacks.length) return null;
  const { best, worst } = extremes(attacks, "rate");
  return {
    id, rq: "rq1", table, categories,
    series: [{ key: "rate", label: "Share flagged", color: INK }],
    percent: true,
    legend: [{ color: GREEN, label: "Edited documents caught (higher is better)" }, { color: RED, label: "Genuine documents wrongly flagged (lower is better)" }],
    title: `How often the ${who} raises a flag`,
    question: "Out of 80 test documents of each kind, how many get flagged for review?",
    takeaway: `It wrongly flags ${pct(genuine.values.rate)} of genuine documents. It catches ${pct(best.values.rate)} of ${best.label.toLowerCase()} but only ${pct(worst.values.rate)} of ${worst.label.toLowerCase()}.`,
    howToRead: "Green bars are edited documents that were caught. The red bar is genuine documents that were wrongly flagged.",
    caveat: "Synthetic documents only, and OCR checks were not running when this was measured.",
  };
}

function unseen(table: ExperimentTable, key: string, names: Record<string, string>, noun: string, phrase: string, unseenLabel: string): ChartSpec | null {
  const categories = table.rows.map((row) => ({
    label: label(names, row[key]),
    values: { seen: num(row.in_distribution_auroc), unseen: num(row.image_auroc) },
  }));
  if (!categories.length) return null;
  const drops = categories.map((item) => ({ item, drop: (item.values.seen ?? 0) - (item.values.unseen ?? 0) })).sort((a, b) => b.drop - a.drop);
  return {
    id: `unseen-${noun}`, rq: "rq3", table, categories,
    series: [
      { key: "seen", label: "Seen in training", color: GREY },
      { key: "unseen", label: unseenLabel, color: INK },
    ],
    reference: { value: 0.5, label: "Guessing (0.50)" },
    title: noun === "attack" ? "Does it still work on a new type of tampering?" : "Does it still work on a new document type?",
    question: `Detection when the test uses ${phrase}.`,
    takeaway: `The biggest drop is for ${drops[0].item.label.toLowerCase()} (${two(drops[0].item.values.seen)} down to ${two(drops[0].item.values.unseen)}).`,
    howToRead: "Light bar: the detector had seen this kind in training. Dark bar: it had not. A big gap means it does not generalise.",
    caveat: "Synthetic documents only.",
  };
}

export function buildSpecs(tables: ExperimentTable[]): { specs: ChartSpec[]; leftover: ExperimentTable[] } {
  const find: Finder = (name) => tables.find((table) => basename(table.name) === name);
  const used = new Set<string>();
  const specs: ChartSpec[] = [];
  for (const table of tables) {
    const key = basename(table.name);
    const builder = builders[key];
    if (!builder) continue;
    const spec = builder(table, find);
    if (spec) {
      specs.push(spec);
      used.add(table.name);
    }
  }
  return { specs, leftover: tables.filter((table) => !used.has(table.name)) };
}

export function summaryLines(tables: ExperimentTable[]): string[] {
  const find = (name: string) => tables.find((table) => basename(table.name) === name);
  const lines: string[] = [];
  const per = find("comparison_per_attack_vs_baselines");
  if (per?.rows.length) {
    const rows = per.rows.map((row) => ({ name: label(ATTACKS, row.scope), auroc: num(row.image_auroc) ?? 0 }));
    const strong = rows.filter((row) => row.auroc >= 0.8).map((row) => row.name.toLowerCase());
    const weak = rows.filter((row) => row.auroc < 0.65).map((row) => row.name.toLowerCase());
    if (strong.length) lines.push(`Detects reasonably well: ${strong.join(", ")}.`);
    if (weak.length) lines.push(`Detects poorly, close to guessing: ${weak.join(", ")}.`);
  }
  const fused = find("comparison_fused_pipeline_operating_point");
  const genuine = fused?.rows.find((row) => String(row.scope).startsWith("genuine"));
  if (genuine) lines.push(`Wrongly flags ${pct(num(genuine.flagged_for_review_or_worse))} of genuine synthetic documents.`);
  lines.push("Every result here uses synthetic documents. No real photographed documents have been tested, so real-world accuracy is unknown.");
  return lines;
}
