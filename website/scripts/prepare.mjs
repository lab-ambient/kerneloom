import "./deployment-results.mjs";
import "./benchmarks.mjs";
import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
const site = "https://lab-ambient.github.io/kerneloom";
const docs = fs
  .readdirSync("../docs")
  .filter((f) => f.endsWith(".md") && f !== "README.md");
fs.mkdirSync("public", { recursive: true });
fs.writeFileSync("public/.nojekyll", "");
fs.writeFileSync(
  "public/sitemap.xml",
  `<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${["", ...docs.map((f) => "docs/" + f.replace(".md", ""))].map((p) => `<url><loc>${site}/${p ? p + "/" : ""}</loc></url>`).join("")}</urlset>`,
);
fs.writeFileSync(
  "public/robots.txt",
  `# For project-path hosting this file is informational; the host-root robots.txt controls crawling.\nUser-agent: *\nAllow: /kerneloom/\nSitemap: ${site}/sitemap.xml\n`,
);
fs.writeFileSync(
  "public/llms.txt",
  `# Kerneloom\n\n> Open-source ONNX optimization experiments for sensor models, by Lab Ambient. Experimental alpha. Uses ONNX Runtime; not a separate inference engine.\n\n## Documentation\n${docs.map((f) => `- [${f.replace(".md", "")}](${site}/docs/${f.replace(".md", "")}/)`).join("\n")}\n\n## Source and evidence\n- [Qualcomm real-device CPU results](${site}/docs/qualcomm-results/)\n- [Temporal compute reduction experiment](${site}/docs/temporal-tail/)\n- [Trained sequence models vs tuned ORT](${site}/docs/sequence-results/)\n- [Structural compression](${site}/docs/structural-compression/)\n- [Source](https://github.com/lab-ambient/kerneloom)\n- [DSADS deployment study](${site}/docs/deployment-results/)\n- [Raw DSADS records](https://github.com/lab-ambient/kerneloom/tree/main/experiments/dsads)\n- [UCI HAR experiment](https://github.com/lab-ambient/kerneloom/tree/main/experiments/uci-har)\n\nModel support is graph-specific. Synthetic architecture fixtures are not certified pretrained checkpoints. Labeled task metrics are optional and explicit. Smaller does not imply faster; failed candidates stay visible. llms.txt is a convenience index, not a guarantee of indexing or citation.\n`,
);
fs.writeFileSync(
  "public/llms-full.txt",
  "# Kerneloom documentation\n\n" +
    docs
      .map(
        (f) =>
          `Source: ${site}/docs/${f.replace(".md", "")}/\n\n${fs.readFileSync(path.join("../docs", f), "utf8")}`,
      )
      .join("\n\n---\n\n"),
);
const icon = `<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#f8f8f5"/><path d="M5 7v18M12 7v18M19 7v18M26 7v18M3 10h26M3 16h26M3 22h26" stroke="#43596b" stroke-width="2.3"/><path d="m6 22 19-12" stroke="#f8f8f5" stroke-width="5"/><path d="m6 22 19-12" stroke="#43596b" stroke-width="2.3"/></svg>`;
fs.writeFileSync("public/icon.svg", icon);
const threads = Array.from(
  { length: 30 },
  (_, i) =>
    `<path d="M ${750 + i * 10} 80 C ${560 + i * 10} 220 ${1150 - i * 9} 390 ${750 + i * 10} 560" fill="none" stroke="${i % 4 === 0 ? "#a3483d" : "#95a3ae"}" stroke-width="2"/>`,
).join("");
await sharp(
  Buffer.from(
    `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630"><rect width="1200" height="630" fill="#f8f8f5"/>${threads}<text x="64" y="115" font-family="sans-serif" font-size="28" fill="#43596b">Lab Ambient / Open source</text><text x="60" y="275" font-family="sans-serif" font-size="88" fill="#222a30">Kerneloom</text><text x="64" y="355" font-family="sans-serif" font-size="32" fill="#43596b">Compare options. Keep the evidence.</text><text x="64" y="530" font-family="sans-serif" font-size="22" fill="#616b73">Measured ONNX optimization for sensor models.</text></svg>`,
  ),
)
  .png()
  .toFile("public/social.png");
