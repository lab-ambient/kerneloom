import { chromium } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import fs from "node:fs";
const browser = await chromium.launch();
const context = await browser.newContext();
const page = await context.newPage();
const url = process.env.KERNELOOM_SITE_URL || "http://localhost:3018/kerneloom";
fs.mkdirSync("../artifacts/website", { recursive: true });
for (const width of [1440, 390]) {
  await page.setViewportSize({ width, height: 1000 });
  await page.goto(url + "/docs/benchmarks/", { waitUntil: "networkidle" });
  await page.evaluate(() => document.fonts.ready);
  if (
    await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)
  )
    throw new Error("page overflow");
  if ((await page.locator("table").count()) < 5)
    throw new Error("missing results tables");
  for (const img of await page.locator(".benchmark-chart img").all())
    if (!(await img.evaluate((x) => x.complete && x.naturalWidth > 0)))
      throw new Error("missing chart");
  const a = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  if (a.violations.length)
    throw new Error(
      JSON.stringify(
        a.violations.map((x) => ({
          id: x.id,
          nodes: x.nodes.map((n) => n.target),
        })),
      ),
    );
  const download = await page.request.get(
    url + "/data/results-linux-x86_64.json",
  );
  if (
    !download.ok() ||
    (await download.json()).selection.selected !== "static_exclude_0"
  )
    throw new Error("download invalid");
  await page.screenshot({
    path: `../artifacts/website/benchmarks-${width}.png`,
    fullPage: true,
  });
}
await browser.close();
console.log(
  "Benchmark tables, charts, JSON downloads, mobile overflow and axe checks passed.",
);
