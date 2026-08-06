# residual-portraiture

Jetson AGX Orin · sm_87 · L4T R36.5 · CUDA 12.6 · cp310

## setup

```bash
sudo apt install -y python3.10-venv python3-pip
./setup_env.sh
```

venv + pinned deps + wheel-gap fixes + verify. idempotent.

verify only:

```bash
.venv/bin/python verify_env.py [--skip-gdn]
```
