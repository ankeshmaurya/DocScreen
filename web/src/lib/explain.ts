import type { ScreeningResponse } from "../api/client";

export type Explanation = {
  headline: string;
  body: string;
  next: string[];
  tone: "good" | "warn" | "bad" | "info";
};

const ISSUER = "Verify the document with its issuer (for example Aadhaar QR or DigiLocker, the income-tax PAN service, or the passport office).";

/** Plain-language meaning of a result, including what the tool cannot tell. */
export function explain(result: ScreeningResponse): Explanation {
  const regions = result.regions.length;
  switch (result.verdict) {
    case "GENUINE_LIKELY":
      return {
        tone: "good",
        headline: "No strong sign of digital editing was found",
        body: "The checks that ran did not find clear signs that this image was edited. That does not prove the document is an original: this tool cannot tell an original from a good photocopy, reprint, or dummy copy.",
        next: [ISSUER],
      };
    case "SUSPICIOUS":
      return {
        tone: "warn",
        headline: "Possible signs of tampering: a person should review",
        body: regions
          ? `${regions} area${regions === 1 ? "" : "s"} of the image look different from the rest of the document (numbered on the image). This is a warning, not proof of forgery.`
          : "Some evidence looks unusual or conflicting. This is a warning, not proof of forgery.",
        next: ["Zoom into the numbered areas and compare them with the rest of the card.", "Compare the extracted fields with what is printed.", ISSUER],
      };
    case "LIKELY_MANIPULATED":
      return {
        tone: "bad",
        headline: "Strong signs that the image was edited",
        body: "Several checks point to changes in this image. A person must still confirm this before anyone is accused or a decision is made.",
        next: ["Escalate to a senior reviewer.", ISSUER],
      };
    case "RECAPTURE_NEEDED":
      return {
        tone: "info",
        headline: "The image is not good enough to judge",
        body: "Quality problems make any tamper check unreliable, so no forgery verdict is given. Anything shown below is best-effort only.",
        next: result.quality.recapture_advice.length ? result.quality.recapture_advice : ["Capture the full document in even light and try again."],
      };
    default:
      return {
        tone: "info",
        headline: "Not enough checks could run to judge",
        body: "Too little evidence was available. This is not a finding of manipulation.",
        next: ["Provide a clearer, larger image of the whole document.", "Check which checks did not run in the module breakdown."],
      };
  }
}

/** Short summary of how many checks produced evidence. */
export function coverageSummary(result: ScreeningResponse) {
  const total = result.modules.length;
  const ran = result.modules.filter((module) => module.status === "ran").length;
  const missing = result.modules.filter((module) => module.status !== "ran").map((module) => module.label || module.name);
  return { ran, total, missing };
}
