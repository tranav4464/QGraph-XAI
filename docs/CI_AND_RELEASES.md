# Continuous verification and releases

GitHub Actions runs the recorded-result audit on Python 3.10 for every push to `main` and every pull request. The workflow installs CPU-compatible test dependencies, executes the mechanics tests and reconstructs all frozen model-arm metrics from the saved predictions.

The workflow is deliberately separate from full model retraining: it does not download Kvasir v2, access patient data, require trained checkpoints or claim a new experiment.

Release tags use semantic versioning. `v1.0.0-rc1` identifies the current research release candidate; a final version must be created only after the authors approve the software license and public-access policy.
