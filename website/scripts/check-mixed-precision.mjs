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
  page.on("pageerror", (error) => errors.push(error.message));
  fs.mkdirSync("../artifacts/mixed-website", { recursive: true });
  for (const width of [320, 390, 1440]) {
    await page.setViewportSize({ width, height: 960 });
    for (const path of [
      "/",
      "/docs/mixed-precision/",
      "/docs/stress-testing/",
      "/docs/mixed-precision-results/",
    ]) {
      await page.goto(base + path, { waitUntil: "networkidle" });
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
        await page
          .locator(".precision-search")
          .screenshot({
            path: `../artifacts/mixed-website/precision-${width}.png`,
          });
        await page
          .getByRole("link", { name: "Run a mixed-precision experiment" })
          .click();
        await page.waitForURL("**/docs/mixed-precision/");
        assert.match(await page.locator("h1").innerText(), /mixed-precision/i);
      } else if (path.includes("results")) {
        assert.ok((await page.locator("table").count()) >= 3);
        assert.match(
          await page.locator("main").innerText(),
          /no latency gate/i,
        );
      }
    }
  }
  assert.deepEqual(errors, []);
  console.log(
    "Mixed-precision UI: 320/390/1440px, all three guides, links, overflow and accessibility passed.",
  );
} finally {
  await browser.close();
}
