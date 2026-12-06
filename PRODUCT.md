# Kerneloom
<!-- impeccable:product-schema 1 -->
## Platform
web
## Stack
Next.js / React, statically exported. Follows the team's previously requested React/Next.js stack and code-first implementation preference.
## Users
Developers evaluating sensor encoder deployment and optimization, with existing ONNX models. Inferred primary website audience from the requested open-source infrastructure project.
## Product Purpose
Make bounded model optimization experiments usable and inspectable: compare actual INT8 candidates against an optimized FP32 baseline, impose fidelity constraints, and retain reproducible evidence.
## Capabilities and Constraints
Python optimization tooling, CPU ONNX Runtime backend, fixed-shape self-contained models. Optional Ambit package export. Experimental alpha, five synthetic architecture fixtures plus UCI HAR and two-platform DSADS classifier studies. Explicit classification policies, deployment budgets, repeated timing and FP16 weight storage are supported. Budgeted random/greedy/beam INT8/FP32 search and deterministic input-stress suites are implemented; the DSADS comparison does not establish search superiority over direct dynamic INT8. Calibration-weighted structural compression and 12 frozen original sequence models are included. The 24 model/platform comparison has one strict win over tuned ORT; all failures remain public. No third-party model weights bundled; no universal speedup or production-readiness claims.
## Brand Commitments
Kerneloom by Lab Ambient. English public content. The team's established direction is warm, comfortable, sophisticated technology, avoiding neon and generic magazine layouts. The user authorized implementation and public GitHub hosting.
## Evidence on Hand
Source, tests, docs/validation.md and local artifact reports. One UCI HAR feature-classifier case study with held-out task metrics, direct ORT/scikit-learn baselines and negative selection results. No customers, endorsements, certified pretrained encoders or PyPI release.
## Product Principles
Explain before asking visitors to install. Make the shortest path reproducible. Keep measured results distinct from conceptual diagrams. Preserve explicit failure and limitation states.

## Public positioning contract

An experiment toolkit for choosing sensor-model optimizations under explicit budgets.

Primary audience: Developers who already have a fixed-shape ONNX sensor model and representative calibration, validation and test data.

Lead with this user value: Choose a deployment candidate with a reproducible record of what passed, failed and changed. Kerneloom organizes graph transformations, ORT recipes, quality gates and independent evaluation in one offline workflow.

Experimental alpha. Compatibility is graph-specific. A smaller or faster candidate is not guaranteed; no qualifying candidate is a valid result. Current optimization selection targets ORT CPU. Separate accelerator confirmation does not establish general GPU or NPU gains.

The maintained [positioning and public copy](docs/positioning.md) defines supported claims, fit, evidence and the next external validation priority. User time savings and adoption advantages remain hypotheses until measured.
