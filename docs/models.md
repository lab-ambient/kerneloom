# Supported graphs and model coverage

Kerneloom accepts a supported ONNX graph, not a model brand. Compatibility depends on the
actual exported operators, shapes, data types and runtime version. A fixture for an architecture
does not certify every model with that architecture or validate a pretrained checkpoint.

## Included architecture fixtures

All fixtures below are deterministic, random and **untrained**. They exercise the software
without external weights or datasets. They share the synthetic sensor-window contract and
are not competitive trained sensor encoders.

| Demo name | Graph structure | Current recipe coverage | Evidence boundary |
|---|---|---|---|
| `mlp` | Flatten, linear projections and ReLU | MatMul projections | Synthetic functional regression |
| `conv` | Temporal convolution, pooling and projection | Conv for static QDQ; projection MatMul | Synthetic functional regression |
| `tcn` | Dilated temporal convolution and residual connection | Conv for static QDQ; projection MatMul | Synthetic functional regression |
| `lstm` | Native ONNX LSTM and projection | Projection head only; recurrence stays FP32 | Does not establish INT8 LSTM support |
| `attention` | Single-head self-attention, residual, LayerNormalization and feed-forward block | Eligible MatMul nodes; no fused-attention kernel claim | Does not certify a pretrained Transformer |

Run an architecture's complete example in its own directory:

```sh
uv run kerneloom demo --architecture tcn --run --out artifacts/tcn-example
uv run kerneloom demo --architecture lstm --run --out artifacts/lstm-example
uv run kerneloom demo --architecture attention --run --out artifacts/attention-example
```

On the local development environment, the TCN, LSTM and attention fixtures executed dynamic INT8
candidates within default numerical thresholds. Their stratified static candidates executed
but did not all satisfy those thresholds. Reports preserve the measurements; successful graph
execution alone is not a successful quality result. Re-run on your own backend before relying
on a candidate.

## Recipe targets

The current dynamic INT8 recipe targets `MatMul` and `Gemm`. Static QDQ recipes target
`MatMul`, `Gemm` and `Conv`. Other supported graph nodes remain in the graph and may run in
floating point. In particular, `LSTM`, `GRU` and `RNN` operators are not quantized by the
current recipes. Runtime optimizations and executed kernels are backend-dependent.

Single-node and joint exclusions are bounded experiments around that operator set. Optional
[greedy/beam search](mixed-precision.md) chooses INT8/FP32 exclusion combinations using measured
quality and resources. Kerneloom does not implement arbitrary bit-width search, structural
pruning, recovery training, learned cross-sensor embeddings or target-specific compiled kernels.

## A new model needs its own evidence

1. Record the exact checkpoint, license, export process and preprocessing.
2. Run `inspect`, then `compatibility MODEL --data MANIFEST` to inspect recipe targets and execute actual inputs.
3. Execute representative windows, including valid missing/noisy conditions where applicable.
4. Run optimization and inspect transformed operators, failed recipes and numerical results.
5. Evaluate independently with task labels when the model provides a legitimate classification output.
6. Validate the selected artifact with the actual deployment backend and hardware.

Named pretrained sensor-model adapters are not bundled. A user-supplied compatible graph can
be tried today, but a broad assertion that all exported models are supported would be inaccurate.

## Native deployment is a separate gate

Local Ambit native conformance passed 24 cases each for the TCN and LSTM selected fixtures. The attention candidate failed with numerical mismatch despite passing Python/ORT optimization. Use `export-ambit --verify-with /path/to/ambit` before relying on a package; no architecture-wide native compatibility claim is made.

## FP16 weight storage (optional)

`include_fp16_storage` adds storage-only compression for constant float32 weight tensors used
by MatMul, Gemm or Conv (at least 256 values). Explicit Cast nodes restore float32 for compute.
It rejects non-finite float16 conversion and still runs the selected quality/resource gates.
This is not a float16 execution backend and does not certify cross-runtime compatibility.
See [deployment results](deployment-results.md) for six trained DSADS feature models and the
one independent latency-budget miss, alongside the successful file-size reductions.

## Frozen trained sequence checkpoints

The [sequence study](sequence-results.md) includes 12 original, small trained ONNX models:
two datasets (UCI HAR and DSADS), three families (CNN, residual TCN and two-block attention),
and seeds 7/19. They consume provided sensor windows with saved train-only normalization.
Exact model hashes, data fingerprints, training protocol and export checks are included.
These are experimental baselines, not pretrained foundation encoders or named SOTA reproductions.

[Prepare exact inputs and run without training](../experiments/sequence-models/README.md).
Logits outputs do not directly satisfy Ambit's `values`/`valid` contract.

Structural compression supports constant-weight MatMul, Gemm without transA and explicit-padding,
ungrouped Conv1D. Dynamic attention products, grouped/depthwise Conv, Conv2D and recurrent
operators are not structurally rewritten. Eligibility does not establish speed or quality:
[algorithm and limits](structural-compression.md).
