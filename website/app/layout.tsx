import type { Metadata } from "next";
import Link from "next/link";
import "@fontsource/manrope/400.css";
import "@fontsource/manrope/500.css";
import "@fontsource/manrope/600.css";
import "@fontsource/manrope/700.css";
import "./style.css";
import { Mark } from "@/components/Brand";
import { site, repo, description } from "@/lib/site";
export const metadata: Metadata = {
  metadataBase: new URL(site + "/"),
  title: {
    default: "Kerneloom — measured optimization for sensor models",
    template: "%s · Kerneloom",
  },
  description,
  alternates: { canonical: site + "/" },
  openGraph: {
    type: "website",
    siteName: "Kerneloom",
    title: "Kerneloom — measured optimization for sensor models",
    description,
    url: site + "/",
    images: [
      {
        url: site + "/social.png",
        width: 1200,
        height: 630,
        alt: "Kerneloom by Lab Ambient — measured optimization for sensor models",
      },
    ],
  },
  twitter: { card: "summary_large_image", images: [site + "/social.png"] },
  icons: { icon: "/kerneloom/icon.svg" },
  robots: { index: true, follow: true },
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <a className="skip" href="#main">
          Skip to content
        </a>
        <header className="header">
          <Link href="/" className="brand">
            <Mark />
            Kerneloom
          </Link>
          <nav aria-label="Main navigation">
            <Link href="/docs/getting-started/">Docs</Link>
            <Link href="/docs/models/">Models</Link>
            <Link href="/docs/deployment-results/">Evidence</Link>
            <a href={repo}>
              GitHub <span aria-hidden="true">↗</span>
            </a>
          </nav>
        </header>
        {children}
        <footer>
          <Link href="/" className="brand">
            <Mark />
            Kerneloom
          </Link>
          <p>
            Built by Lab Ambient.
            <br />
            Measured, open, and still evolving.
          </p>
          <div>
            <a href={repo + "/blob/main/LICENSE"}>Apache-2.0</a>
            <Link href="/docs/faq/">FAQ</Link>
            <a href={repo + "/issues"}>Contribute</a>
            <a href="/kerneloom/llms.txt">llms.txt</a>
          </div>
          <small>Experimental alpha · No telemetry in the CLI</small>
        </footer>
      </body>
    </html>
  );
}
