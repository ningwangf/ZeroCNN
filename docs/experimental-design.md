# Experimental Design (Summary)

## Goal
Benchmark joint phase-defocus optimization under approximate defocus.

## Case matrix
- Plane: `{single, dual}`
- Architecture: `{baseline U-Net, inversion-consistency U-Net, transformer-enhanced U-Net}`
- Loss: `{data fidelity, normalized intensity, total variation regularized, hybrid}`

Total: `2 x 3 x 4 = 24` cases.

## Sampling for robustness
- Seeds: 5
- Initial defocus scales: 5 (`0.70, 0.85, 1.00, 1.15, 1.30`)

Total non-GS runs: `24 x 5 x 5 = 600`.
Paired GS runs: 600 matched runs.

## Metric roles
- Training/selection metric: intensity-domain objective.
- Final evaluation: phase-domain quality (Phase RMSE, SSIM), with Intensity RMSE as physics-fit indicator.
