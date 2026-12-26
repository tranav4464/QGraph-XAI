# Continuous verification and releases

GitHub Actions runs the recorded-result audit on Python 3.10 for every push to `main` and every pull request. The workflow installs CPU-compatible test dependencies, executes the mechanics tests and reconstructs all frozen model-arm metrics from the saved predictions.

The workflow is deliberately separate from full model retraining: it does not download Kvasir v2, access patient data, require trained checkpoints or claim a new experiment.

Release tags use semantic versioning. `v1.0.0-rc1` records the release candidate and `v1.0.0` identifies the MIT-licensed research artifact release. The manuscript and Kvasir v2 dataset remain subject to their own publication and dataset terms.


