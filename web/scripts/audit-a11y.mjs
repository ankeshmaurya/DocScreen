import { chromium } from "@playwright/test";
import { launch } from "chrome-launcher";
import lighthouse from "lighthouse";

const chrome = await launch({
  chromePath: chromium.executablePath(),
  chromeFlags: ["--headless=new", "--no-sandbox"],
});

try {
  const url = process.env.LIGHTHOUSE_URL ?? "http://localhost:8000/";
  const report = await lighthouse(url, {
    port: chrome.port,
    onlyCategories: ["accessibility"],
    logLevel: "error",
  });
  const score = Math.round((report?.lhr.categories.accessibility.score ?? 0) * 100);
  console.log(`Lighthouse accessibility score: ${score}`);
  if (score < 95) {
    process.exitCode = 1;
  }
} finally {
  await chrome.kill();
}
