# Docker Usage

This project can run with NVIDIA TensorFlow container parity.

## Build

```bash
docker build -t zerocnn:tf24.09 -f docker/Dockerfile .
```

## Run (GPU)

```bash
docker run --rm -it --gpus all \
  -v "$PWD":/workspace/ZeroCNN \
  -w /workspace/ZeroCNN \
  zerocnn:tf24.09 bash
```

## Notes

- On SLURM/DGX, if your site already uses `pyxis` with `nvcr.io/nvidia/tensorflow:24.09-tf2-py3`, keep that as the primary execution path for reproducibility with cluster jobs.
- Docker here is primarily for local reproducibility and onboarding.
