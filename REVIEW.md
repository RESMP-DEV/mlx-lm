<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/mlx-lm

## What matters

- This checkout is the RESMP-DEV research fork; preserve upstream history and third-party authorship when importing work.
- A new model file in `mlx_lm/models` is named the same as the `model_type` in the model's `config.json`.
- LoRA support relies on the generic conversion in `mlx_lm/tuner/utils.py`; a model adds a `to_lora` method only when it uses layer types the converter does not handle.
- New code is covered by tests; a new model type gets a test in `tests/test_models.py`.
- Code comments stay concise, usually 1-2 lines, in ASD-STE100 Simplified Technical English with simple wordings.
- AI-generated code is allowed, but the author is responsible for every line and must explicitly disclose how AI was employed.

## Blocking

- A change that adds a model file whose name does not match the `model_type` in `config.json`.
- A change that adds a new model type without a test in `tests/test_models.py`.
- A change that adds LoRA support for a model with custom layer types without adding `to_lora` to it, or that handles a standard layer by special-casing the model instead of the converter's type list.
- A change that adds a new model without using the `new_model.md` pull request template.
- A change whose PR body does not disclose the manner in which AI was employed.

## Accepted

- Do not flag AI-generated code as a defect; `CONTRIBUTING.md` allows it and puts responsibility for every line on the author.
- Do not flag the permanent no-upstream policy or the fetch-only upstream and vendor remotes as missing contribution plumbing; `AGENTS.md` owns that decision.

## Severity calibration

- **critical:** Upstream history or third-party authorship is destroyed, or a credential leaks.
- **high:** A model loads under the wrong `model_type`, or the LoRA or test contract is broken.
- **medium:** A missing test, template, or co-change that does not break the contract.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `python -m unittest discover tests/` passes on the change.
- `uvx pre-commit run --all` passes on the change.
