# Contributing to ChestEye

Check existing issues and pull requests before starting. For a change in behavior, describe the current result, the expected result and why it matters. Include the detector stage, box coordinates and fusion threshold when relevant.

## Run the tests

From the repository root, use a fresh Python 3.12 virtual environment and run:

```sh
python -m pip install -r requirements-test.txt
python -m pytest
```

See [CI](.github/workflows/ci.yml) for the full checks. Report skipped tests and any hardware or model dependencies. A passing unit test does not establish model quality.

## Keep the change reproducible

- For a regression, add a failing test first. A useful example for ChestEye is two synthetic prediction rows with expected fused coordinates.
- Include the exact command and before/after result. If a metric changes, identify the data split and evaluation settings.
- Use synthetic data only. Never upload patient images, DICOM headers or clinical notes. This project is for research only.
- Follow the [private reporting process](SECURITY.md) for security concerns.
