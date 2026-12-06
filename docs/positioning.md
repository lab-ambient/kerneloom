# Kerneloom positioning and public copy

## Positioning

**Compare ONNX optimizations. Keep the evidence.**

An experiment toolkit for choosing sensor-model optimizations under explicit budgets.

## Who it serves

Developers who already have a fixed-shape ONNX sensor model and representative calibration, validation and test data.

## Practical value

Choose a deployment candidate with a reproducible record of what passed, failed and changed. Kerneloom organizes graph transformations, ORT recipes, quality gates and independent evaluation in one offline workflow.

## When to choose it

Use it when comparing several supported recipes and preserving the selection decision would otherwise require your own experiment harness. Direct ONNX Runtime is a simpler choice when you already know the recipe and have an evaluation workflow.

## Current boundary

Experimental alpha. Compatibility is graph-specific. A smaller or faster candidate is not guaranteed; no qualifying candidate is a valid result. Current optimization selection targets ORT CPU. Separate accelerator confirmation does not establish general GPU or NPU gains.

## Evidence behind the claim

The published sequence comparison has one strict win in 24 model/platform cases against a tuned direct-ORT grid. Other studies have different controls and acceptance rules; keep their denominators and failures separate.

[Comparison](comparison.md) · [Sequence results](sequence-results.md) · [Backend results](backend-results.md)

## Reusable public copy

Repository description:

> Compare ONNX optimization candidates against quality, size and latency budgets, with reports that retain failed outcomes.

Directory or launch introduction:

> Choose a deployment candidate with a reproducible record of what passed, failed and changed. Kerneloom organizes graph transformations, ORT recipes, quality gates and independent evaluation in one offline workflow. Experimental alpha. Compatibility is graph-specific. A smaller or faster candidate is not guaranteed; no qualifying candidate is a valid result. Current optimization selection targets ORT CPU. Separate accelerator confirmation does not establish general GPU or NPU gains.

Feedback request:

> Try the documented workflow with your own supported inputs. Tell us what you were trying to do, where setup or integration failed, and whether the output was useful. Reproducible failures are useful feedback.

## Claims to avoid

A new inference engine; universally faster than ORT; lossless compression across all models; measured battery or RAM savings; unique quantization mathematics.

Describe implemented capabilities as implemented, repository measurements as scoped measurements, and hoped-for user benefits as hypotheses until externally tested. Keep the baseline, hardware, quality rule and failure count beside performance claims. Do not turn a synthetic fixture, local multi-node demo or compilation check into a real-world deployment claim.

## Next validation priority

Have external developers evaluate their own models and report setup effort, unsupported graphs and whether the report helped them choose a deployment recipe.

## New workflow experiment

15/15 decisions matched an independent constraint oracle across five synthetic graph families and three policies. 5 runs selected a graph; 10 returned no feasible candidate. All 5 selected graphs passed held-out fidelity checks, and all 5 attempts to reuse validation data were rejected.

Synthetic engineering cases. [Protocol and complete outcomes](positioning-experiment.md). External adoption and time-saving claims still need external validation.

## Implemented core improvement (December 6, 2026)

See [budget-reuse](budget-reuse.md) for the shipped feature, real-data comparison, measured costs and explicit limits. Preserve the earlier synthetic audits as separate engineering evidence.

## Current core capability update

See [layer-allocation](layer-allocation.md) for the new opt-in capability, its executable matched comparison, negative controls and adoption limits. Earlier experiment records above remain historical evidence; they do not imply superiority over equivalently configured tools.
