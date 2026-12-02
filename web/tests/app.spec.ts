import { expect, test } from "@playwright/test";

test("upload and sample states are usable", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "The evidence viewer is ready" })).toBeVisible();
  await page.getByRole("button", { name: "Try a sample" }).click();
  await expect(page.getByRole("menuitem", { name: "genuine", exact: true })).toBeVisible({ timeout: 20_000 });
  await page.getByRole("menuitem", { name: "genuine", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Inspect the original capture" })).toBeVisible();
  await expect(page.getByText("Download report")).toBeVisible();
});

test("compare, retake, reviewer decision and exports are available", async ({ page }) => {
  await page.route("**/api/screen", async (route) => {
    const response = await route.fetch();
    const payload = await response.json();
    payload.verdict = "RECAPTURE_NEEDED";
    payload.quality.recapture_advice = ["Blur across the document: hold the camera steady and retake in even light."];
    await route.fulfill({ response, json: payload });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Try a sample" }).click();
  await page.getByRole("menuitem", { name: "blurry genuine", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Retake the photo" })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("region", { name: "Retake the photo" }).getByText(/Blur across the document/)).toBeVisible();
  await expect(page.getByText("Risk band")).toHaveCount(0);
  await page.getByRole("switch", { name: "Compare overlay" }).click();
  await expect(page.getByRole("switch", { name: "Compare overlay" })).toBeChecked();
  await page.getByRole("button", { name: "Escalate" }).click({ force: true });
  await page.getByRole("textbox", { name: "Reviewer note" }).fill("Capture is acceptable for escalation.");
  await expect(page.getByRole("button", { name: "Download JSON" })).toBeVisible();
  const [jsonDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Download JSON" }).click(),
  ]);
  expect(jsonDownload.suggestedFilename()).toMatch(/\.json$/);
  const [pdfDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Download report" }).click(),
  ]);
  expect(pdfDownload.suggestedFilename()).toMatch(/\.pdf$/);
});

test("upload a local demo image", async ({ page }) => {
  await page.goto("/");
  await page.locator('input[type="file"]').first().setInputFiles("../data/demo/genuine.png");
  await expect(page.getByRole("heading", { name: "Inspect the original capture" })).toBeVisible({ timeout: 30_000 });
});

test("research, models and settings pages render", async ({ page }) => {
  await page.goto("/research");
  await expect(page.getByRole("heading", { name: "Research" })).toBeVisible();
  await page.goto("/models");
  await expect(page.getByRole("heading", { name: "Models" })).toBeVisible();
  await page.goto("/settings");
  await expect(page.getByRole("heading", { name: "Settings" })).toBeVisible();
  await expect(page.getByText("Keyboard shortcuts")).toBeVisible();
});
