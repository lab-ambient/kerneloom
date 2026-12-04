import { chromium } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import fs from "node:fs";
const browser = await chromium.launch();
const context = await browser.newContext();
const page = await context.newPage();
const base =
  process.env.KERNELOOM_SITE_URL || "http://localhost:3018/kerneloom";
fs.mkdirSync("../artifacts/website", { recursive: true });
for (const width of [1440, 390]) {
  await page.setViewportSize({ width, height: 1000 });
  for (const path of ["/", "/docs/deployment-results/"]) {
    await page.goto(base + path, { waitUntil: "networkidle" });
    await page.evaluate(() => document.fonts.ready);
    if (
      await page.evaluate(
        () => document.documentElement.scrollWidth > innerWidth,
      )
    )
      throw Error("overflow: " + path);
    const audit = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
      .analyze();
    if (audit.violations.length)
      throw Error(
        JSON.stringify(
          audit.violations.map((x) => ({
            id: x.id,
            nodes: x.nodes.map((n) => n.target),
          })),
        ),
      );
    if (path.includes("deployment")) {
      if ((await page.locator("table").count()) !== 14)
        throw Error("missing results tables");
      for (const platform of ["linux", "macos"]) {
        const response = await page.request.get(
          base + `/data/dsads-results-storage-${platform}.json`,
        );
        if (!response.ok() || (await response.json()).runs.length !== 6)
          throw Error("invalid download");
      }
    }
    await page.screenshot({
      path: `../artifacts/website/${path === "/" ? "home" : "deployment"}-${width}.png`,
      fullPage: false,
    });
  }
}
await browser.close();
console.log(
  "Home and deployment results: desktop/mobile, 14 tables, downloads, overflow and accessibility passed.",
);
