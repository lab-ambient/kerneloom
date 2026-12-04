# Reproducible input stress tests

Kerneloom can require a quantized model to preserve its FP32 reference under explicit input
perturbations. Each candidate sees the **same perturbed records**. Clean quality cannot mask a
failed stress scenario. These are finite sensitivity tests, not certification of real-world
sensor reliability or a guarantee against all distribution shifts.

## Strict suite format

Pass this JSON as `optimize --stress-suite stress.json`. Bindings and axes must match your
model; the following example is for the built-in `[1, 128, 6]` signal and `[1]` boolean presence
inputs. Axes refer to one model invocation, **including the batch axis**, not the NPZ record axis.

```json
{
  "version": 1,
  "seed": 7,
  "scenarios": [
    {
      "name": "noise",
      "transforms": [{"input": "signal", "kind": "noise", "amount": 0.05}]
    },
    {
      "name": "bias_shift",
      "transforms": [{"input": "signal", "kind": "offset", "amount": 0.10}]
    },
    {
      "name": "gain_shift",
      "transforms": [{"input": "signal", "kind": "gain", "amount": 1.05}]
    },
    {
      "name": "missing_input",
      "transforms": [
        {"input": "signal", "kind": "dropout", "axis": 2, "indices": [0, 1, 2, 3, 4, 5], "fill": 0},
        {"input": "present", "kind": "dropout", "axis": 0, "indices": [0], "fill": false}
      ]
    }
  ]
}
```

| Kind | Meaning | Units |
|---|---|---|
| `noise` | Independent zero-mean Gaussian perturbation | `amount` is strictly positive standard deviation in input units |
| `offset` | Add a constant | `amount` in input units |
| `gain` | Multiply values | `amount` is the multiplier, not the change from one |
| `dropout` | Fill explicitly listed axis indices | `fill` must match float32 or bool binding type |

Choose magnitudes from your deployment's sensor specification, normalization and actual
recordings. The toolkit does not infer physical units or fit scales from test data. For
standardized features, `0.05` is in standardized feature units; it does not mean 0.05 g or a
5% raw-sensor error. Offset is a constant bias stress, not a temporal drift process.

Scenarios are independent; transformations **within** one scenario apply sequentially.
Noise is seeded by suite seed, scenario name, sample ID and transform position, so it is
stable across candidates and sample reordering. Dataset values are copied on read; source
archives are never mutated. Seeded generation assumes the recorded NumPy version.
Unknown keys, invalid/duplicate indices, non-finite amounts, unsupported types and overflow
are rejected. Limits: 12 scenarios, 16 transformations per scenario; IDs and scenario names
must be unique within their respective lists. Integer inputs are not perturbed.

Masks are never guessed. If losing a modality requires changing validity, explicitly include
its boolean binding transformation as well as the value transformation. A model without a
missing-input contract may not have meaningful behavior when channels are removed. In the
DSADS study, filling standardized features with zero means training-mean imputation, not
literal zero sensor readings or a physical dropout simulation.

## Two different questions

1. **How did stress affect the original model?** With labels, each scenario reports FP32's
   absolute accuracy, macro F1, support and confusion matrix. Compare with its clean metrics.
2. **Did quantization add unacceptable damage?** The candidate is compared with FP32 on the
   same stressed inputs. Every scenario must pass the selected quality policy independently.

A quantizer cannot recover a sensor capability the FP32 model never learned. Preserving bad
reference predictions is not good task performance. Use `min_accuracy` with the classification
policy when the application has an absolute requirement, and inspect per-condition metrics.
The current gate evaluates each whole scenario plus per-class recall, not every demographic
or original condition subgroup independently. Numerical fidelity uses the worst output row.

Labels are assumed invariant under each declared transform. That assumption needs domain
review: large perturbations can destroy label meaning. Without labels, fidelity is measured,
not task accuracy. Calibration uses the original calibration dataset; this feature does not
silently augment calibration or train the model on stress examples.

## Independent evaluation and audit

`evaluate --run DIR` validates sample IDs, source groups and exact input fingerprints against
both development splits **before** applying perturbations. Renaming a noise scenario cannot
bypass split checks. The saved suite is reapplied to held-out records and hashed canonically.
A changed suite is rejected. The holdout report contains all scenario metrics and the saved
quality-policy decision; it never changes selection. Latency must be confirmed separately.

Keep test records, model hashes, preprocessing, settings, suite and environment with the report.
Existing exact-duplicate checks do not detect every near duplicate or falsified group label.
For a new deployment, collect a genuinely independent test set beyond reused public subjects.
