# Benchmark maintenance

For measurement declarations and estimated-workflow reporting, see
[`reporting/README.md`](reporting/README.md#measurement-declarations).

When changing a benchmark with a `MEASUREMENT_CONTRACT` declaration:

- Check whether the measured operation, metric units/meaning or timer boundary
  changes. If so, bump the compatibility version and update its description;
  ordinary API refactors and performance improvements can keep the version when
  measurement meaning stays the same.
- Review `dataset_keys` and `comparison_keys` when adding or changing inputs,
  models, configuration or execution settings relevant to performance. Values
  are captured per run; do not bump versions for each dataset or setting value.
  Changing which keys are recorded requires an explicit compatibility review.
- Review the consuming recipe in `reporting/estimated_workflow.py` when changing
  a contract. Update the expected operation/version or scaling metric deliberately;
  do not silently make measurements with different meanings comparable.
- Update affected capture/reporting tests and the synthetic `example-input.json`
  when needed. Run focused tests for changed behavior; keep the staged-artifact
  collection and renderer interface covered together.
- Preserve original outcomes and saved declarations. Do not fill missing legacy
  metadata from current code or relax correctness checks to qualify a measurement.

Reviewers should check these points when a change affects a declared measurement.
Declarations document compatibility; tests cannot establish semantic equivalence
or validate scaling assumptions automatically.
