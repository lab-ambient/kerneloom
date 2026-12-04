import { chromium } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import assert from "node:assert/strict";
import fs from "node:fs";
const base =
  process.env.KERNELOOM_SITE_URL || "http://127.0.0.1:3026/kerneloom";
const browser = await chromium.launch();
try {
  const context = await browser.newContext();
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  fs.mkdirSync("../artifacts/structural-website", { recursive: true });
  for (const width of [320, 390, 1440]) {
    await page.setViewportSize({ width, height: 960 });
    for (const path of [
      "/",
      "/docs/structural-compression/",
      "/docs/sequence-results/",
    ]) {
      const response = await page.goto(base + path, {
        waitUntil: "networkidle",
      });
      assert.equal(response.status(), 200);
      assert.equal(await page.locator("h1").count(), 1);
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
        `${width} ${path} overflow`,
      );
      const audit = await new AxeBuilder({ page })
        .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
        .analyze();
      assert.deepEqual(
        audit.violations.map((v) => ({
          id: v.id,
          nodes: v.nodes.map((n) => n.target),
        })),
        [],
        `${width} ${path}`,
      );
      if (path === "/") {
        await page.locator(".structural-study").screenshot({
          path: `../artifacts/structural-website/study-${width}.png`,
        });
        assert.match(
          await page.locator(".structural-study").innerText(),
          /1\/24 model\/platform cases/,
        );
        await page
          .getByRole("link", { name: "Inspect all 24 outcomes" })
          .click();
        await page.waitForURL("**/docs/sequence-results/");
      } else if (path.includes("results")) {
        assert.equal(await page.locator("table").count(), 8);
        assert.match(await page.locator("main").innerText(), /FAIL/);
      }
    }
  }
  assert.deepEqual(errors, []);
  console.log(
    "Structural UI: desktop/mobile, evidence links, accessibility, no overflow or runtime errors.",
  );
} finally {
  await browser.close();
}
