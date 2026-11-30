# Security

GoalBC and LeRobot checkpoints use JSON and safetensors. Native robomimic files
use PyTorch's restricted `weights_only=True` loader, with no arbitrary-pickle
fallback. SHA-256 detects changed files but does not prove
authorship. Use trusted artifact sources. Dataset ZIPs are read by robogogogo's
validated episode reader without extraction.

Exported workflows launch a local Python process and contain local absolute
paths. Inspect workflow commands before running files from others. This package
does not upload datasets, model weights or telemetry. Do not use this simulator
baseline as a real robot safety controller.

Report vulnerabilities using GitHub's private vulnerability reporting for
Exciton-Research/robopolicy when available; otherwise contact the maintainers
without publishing secrets or an active exploit.
