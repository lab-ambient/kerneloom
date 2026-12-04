"use client";
import { useEffect, useRef, useState } from "react";

/** Decorative motion runs only while visible, allowed and explicitly enabled. */
export function useMotionControl() {
  const ref = useRef<HTMLDivElement>(null);
  const [enabled, setEnabled] = useState(true);
  const [visible, setVisible] = useState(false);
  const [hidden, setHidden] = useState(false);
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
    const syncPreference = () => setReduced(preference.matches);
    const syncVisibility = () =>
      setHidden(document.visibilityState === "hidden");
    syncPreference();
    syncVisibility();
    preference.addEventListener("change", syncPreference);
    document.addEventListener("visibilitychange", syncVisibility);
    const observer =
      typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver(
            ([entry]) => setVisible(entry.isIntersecting),
            { threshold: 0.1 },
          )
        : null;
    if (ref.current && observer) observer.observe(ref.current);
    if (!observer) setVisible(true);
    return () => {
      observer?.disconnect();
      preference.removeEventListener("change", syncPreference);
      document.removeEventListener("visibilitychange", syncVisibility);
    };
  }, []);
  return {
    ref,
    enabled,
    reduced,
    running: enabled && visible && !hidden && !reduced,
    toggle: () => setEnabled((value) => !value),
  };
}
