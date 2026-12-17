# overlayccl_core

The parts of the OverlayCCL implementation that both controllers in this repository
depend on, vendored so the artifact runs on its own:

- `simulator/`: the calibrated Neuron collective simulator (Phase 1).
- `search/problems*.py`: the problem registry. Importing
  `search.problems_all_catalogs` registers the 40 production problems under their short
  names (`moe_coverage_1`, ...); the other catalogs register OverlayCCL's own problems.
- `search/correctness_test.py`, `search/evaluate_algo.py`: the correctness gate (CPU
  mock-collective emulator at world sizes 4 and 8) and the simulator benchmark that
  `harness/score_service.py` calls.
- `search/strategy_enumerate_phase3.py` and `prompts/`: the OverlayCCL strategy-enumeration
  prompts used by `harness/run_overlay_search.py`.
- `experiments/run_search.py`, `codegen/`: helpers the gate imports.

The catalog modules keep the docstrings and comments they had during the original
campaign. Paths that used to point at a cluster checkout are env-overridable
(`ACC_REPO` selects this directory; `OVERLAYCCL_TRAIN_SCRIPTS` locates optional real-model
fixtures, which none of the 40 problems uses).
