import { chromium, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
const browser = await chromium.launch();
const context = await browser.newContext({ reducedMotion: "no-preference" });
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const base =
  process.env.KERNELOOM_SITE_URL || "http://localhost:3018/kerneloom";
const animationTime = (locator) =>
  locator.evaluate((node) =>
    Number(node.getAnimations()[0]?.currentTime ?? -1),
  );
for (const width of [1440, 390]) {
  await page.setViewportSize({ width, height: 1000 });
  await page.goto(base + "/", { waitUntil: "networkidle" });
  const weave = page.locator(".weave"),
    network = page.locator(".neural-network");
  await weave.scrollIntoViewIfNeeded();
  await expect(weave).toHaveAttribute("data-running", "true");
  await expect(network).toHaveAttribute("data-running", "false");
  const signal = page.locator(".weave-signal").first();
  const start = await animationTime(signal);
  await page.waitForTimeout(250);
  expect(await animationTime(signal)).toBeGreaterThan(start + 100);
  await weave.getByRole("button", { name: "Pause signals" }).click();
  await expect(weave).toHaveAttribute("data-running", "false");
  await signal.evaluate(async (node) => {
    await Promise.all(node.getAnimations().map((animation) => animation.ready));
  });
  const stopped = await animationTime(signal);
  await page.waitForTimeout(250);
  expect(await animationTime(signal)).toBeCloseTo(stopped, 1);
  await weave.getByRole("button", { name: "Play signals" }).click();
  await page.getByRole("button", { name: "INT8", exact: true }).click();
  await page.getByRole("button", { name: "FP32", exact: true }).click();
  await page.getByRole("button", { name: "INT8", exact: true }).click();
  await page.waitForTimeout(1300);
  await expect(weave).toHaveClass(/compact/);
  await weave.screenshot({
    path: `../artifacts/website/neural-weave-${width}.png`,
  });
  await network.scrollIntoViewIfNeeded();
  await expect(network).toHaveAttribute("data-running", "true");
  await expect(weave).toHaveAttribute("data-running", "false");
  await page.waitForTimeout(1650);
  await network.screenshot({
    path: `../artifacts/website/neural-network-${width}.png`,
  });
  await network.getByRole("button", { name: "Pause network" }).click();
  await expect(network).toHaveAttribute("data-running", "false");
  await network.getByRole("button", { name: "Play network" }).click();
  await expect(network).toHaveAttribute("data-running", "true");
  await page.evaluate(() => {
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      value: "hidden",
    });
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect(network).toHaveAttribute("data-running", "false");
  await page.evaluate(() => {
    delete document.visibilityState;
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect(network).toHaveAttribute("data-running", "true");
  const audit = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(audit.violations).toEqual([]);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(network).toHaveAttribute("data-running", "false");
  await expect(
    network.getByRole("button", { name: "Reduced motion" }),
  ).toBeDisabled();
  expect(
    await network
      .locator(".neural-signal")
      .first()
      .evaluate((n) => getComputedStyle(n).animationName),
  ).toBe("none");
  await weave.scrollIntoViewIfNeeded();
  await expect(weave).toHaveAttribute("data-running", "false");
  await page.getByRole("button", { name: "FP32", exact: true }).click();
  await expect(weave).not.toHaveClass(/compact/);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
  await page.emulateMedia({ reducedMotion: "no-preference" });
}
await page.locator(".neural-network").scrollIntoViewIfNeeded();
const frames = await page.evaluate(
  () =>
    new Promise((resolve) => {
      const times = [];
      let last = performance.now();
      function sample(t) {
        times.push(t - last);
        last = t;
        if (times.length < 90) requestAnimationFrame(sample);
        else resolve(times.slice(1).sort((a, b) => a - b));
      }
      requestAnimationFrame(sample);
    }),
);
console.log(
  `Observed mobile-viewport frame interval p95: ${frames[Math.floor(frames.length * 0.95)].toFixed(1)} ms (local headless sample).`,
);
expect(errors).toEqual([]);
await browser.close();
console.log(
  "Neural motion: propagation, pause/resume, viewport/visibility suspension, rapid precision switching, reduced motion and accessibility passed.",
);
