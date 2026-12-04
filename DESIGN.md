---
name: Kerneloom
description: Porcelain, graphite and slate; clear evidence with room to breathe.
colors:
  paper: "#f8f8f5"
  ink: "#222a30"
  muted: "#616b73"
  line: "#d8dde0"
  accent: "#43596b"
  accent-hover: "#2d4151"
  result: "#a3483d"
  surface: "#edf0f2"
  surface-deep: "#232e38"
  thread-muted: "#95a3ae"
  thread-accent: "#9b655c"
typography:
  family: "Manrope, sans-serif"
  display: "clamp(44px, 4.8vw, 70px)"
  headline: "clamp(32px, 3.4vw, 48px)"
  body: "16px / 1.7"
  code: "ui-monospace, SFMono-Regular, Consolas, monospace"
rounded:
  controls: "3–6px"
  terminal: "12px"
spacing:
  desktop-gutter: "32px minimum"
  mobile-gutter: "22px"
  section: "84–100px"
  mobile-section: "60px"
---

# Kerneloom design system

## Direction

A precise tool with room to breathe. The public site uses porcelain surfaces, graphite text
and low-saturation slate blue. Warm red is reserved for measured results and focus. The woven
precision geometry preserves the product's identity without a colored panel around it.
No neon, glossy surfaces, gradients, shadows or magazine-style imagery.

The homepage is a product introduction and evidence exploration surface. Documentation is a
reading surface. Both use the same restrained palette and self-hosted Manrope at weights
400, 500, 600 and 700. Typography uses at most -0.04em tracking, balanced headings and normal
sentence case. Technical monospace is limited to commands, files and code.

## Page sequence

1. The hero contains the product proposition, primary action, source link and concept animation.
   Benchmark numbers, selectors and plots belong below the introduction.
2. A compact definition connects the proposition to the software's role.
3. The results atlas presents every model on both platforms, with file-size and latency views.
   Headline gains follow the chart, together with the baseline and experiment scope.
4. A pale slate section provides a larger, independent single-model comparison.
5. The workflow connects inputs, candidate recipes and output artifacts.
6. A model-coverage matrix, dark installation terminal and FAQ complete the path to use.

## Color roles

Paper is the main canvas. Surface is a subtle blue-gray field for detailed comparisons and
code in documentation. Surface-deep is the terminal background; its text and secondary labels
use light slate tones with sufficient contrast. Accent is the action and selected-control color.
Muted text stays readable rather than fading to decorative gray.

Result red emphasizes observed gains that meet the stated gates. Failures remain visible in
neutral/slate colors with explicit text. Color is never the only indication of success or
failure. SVG illustrations, generated benchmark assets and social previews use the same palette.

## Layout and rhythm

The content basis is 1320px with minimum 32px desktop gutters. The 96px header is quiet and
unfilled. The hero uses equal columns, 70px gap, 64/72px vertical padding and a 345px-high woven
figure. Major section intros pair a headline with a short explanation; sections have generous
space between them and compact grouping within them.

The atlas has two platform columns on wide screens and one below 850px. The comparison section
also stacks below 850px. General split sections stack below 720px with 22px gutters and 60px
vertical padding. Tables preserve local horizontal scrolling rather than shrinking the text.

Workflow diagrams use meaningful connections and filenames, not decorative icon cards.
Coverage uses aligned rows. The installation terminal is the main dark surface. FAQ uses
native details/summary controls beside a quiet section heading.

## Evidence components

### Results atlas

Reads the build-generated projection of committed DSADS records. Shows all twelve records
with six per platform. The metric switch selects file bytes or p50 latency. Each plotted value
is normalized to its own model's optimized ORT FP32 baseline. The shared zero-based scale runs
from 0% to 125%; the reference is explicitly marked at 100%. Bar lengths must match the source
ratios, including slower outcomes. No-selection rows show only the reference and a text label.
Budget failures keep their measured bar and a visible failure label.

### Single-model comparison

Platform switching preserves model size and training seed. The model selector exposes every
record, including budget failures and no-selection outcomes. File size and latency use separate
zero-based bar scales. Accuracy, recipe and budget status remain visible beside the resource
results. Headline maxima are labeled as best observed and scoped to a platform and model.
Equivalent direct recipes and complete records are linked from the evidence sections.

### Precision weave

FP32 begins as 32 expanded strands; INT8 gathers into eight bundles. The 1,150ms quartic ease-out
morph changes actual Bézier geometry. Rapid reversal continues from current geometry.
A six-second signal sequence travels through eight selected strands, activating sixteen
intermediate nodes. It is labeled concept artwork and never changes or supplies measured results.
The user can pause the signals independently of switching precision.

### Neural propagation

The workflow includes a six-layer, 44-node network illustration. Curved connections carry
staggered signal segments from input through four hidden layers to output. Node activations
and expanding outlines follow the propagation, with a 6.8-second cycle. This explains the
visual idea of a representation and is explicitly labeled as concept artwork, not live inference.
Input/hidden/output labels use HTML so they remain readable at mobile sizes.

Both illustrations share a motion controller: intersection and document-visibility observers
pause CSS animations outside the viewport or hidden tab; explicit pause/resume retains the
user's choice. No continuously running JavaScript animation loop is used for signal playback.
Precision morphing alone uses a bounded requestAnimationFrame sequence.

## Accessibility and interaction

Every control has a visible focus treatment. Segmented controls expose pressed state, selects
have labels and results have readable text equivalents. Measurements use tabular numerals.
Reduced-motion preferences disable propagation loops, show static nodes and switch the weave
directly. Visible pause buttons become a disabled “Reduced motion” indicator. Chart bar
transitions last 650ms. All results remain available without hover interactions.

Verify the hero, both chart modes, all model selections and negative outcomes at desktop,
intermediate and narrow mobile widths. Check the actual rendered page, chart scale fidelity,
keyboard controls, color contrast, downloads and console errors before publishing.
