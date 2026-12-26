# Data and checkpoints

Kvasir v2 is an external dataset and is not redistributed here. The repository includes manifests and integrity records, not the original images. Users must obtain the archive from the official dataset provider and comply with its terms.

The recorded result package does not include trained neural-network checkpoints. Consequently:

- the included verifier checks consistency of saved predictions and metrics;
- exact fresh inference requires the corresponding checkpoints;
- the repository does not claim clean-environment retraining until that workflow has been independently verified;
- no patient-level generalization claim can be made from the public image archive because patient and examination identifiers are unavailable.

This separation prevents a recorded result from being mistaken for a newly rerun experiment.


