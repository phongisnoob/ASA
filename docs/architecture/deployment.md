# Deployment

## Docker Compose

The M2, M3, and M4 services have independent images and a shared temporary
work volume. M2 keeps the Python package environment separate from the MFA
Conda environment; M3 has a CPU-first PyTorch image; M4 is CPU-only. The Gradio
container is the only service published to the host.

```powershell
Copy-Item .env.example .env
# Set ASA_MFA_ACOUSTIC_MODEL to an installed model name/path.
# Mount the pinned XLS-R directory and a verified M3 CTC checkpoint outside Git.
docker compose config
docker compose up --build
```

Health checks indicate each API process is responding. They do not claim model
readiness. The UI displays the missing model/dependency list when inference is
unavailable. Configure a permission-cleared example separately using
`ASA_DEMO_EXAMPLE_BUNDLE=/examples/bundle.json` and the external directory
`ASA_DEMO_BUNDLE_DIR`.

### GPU inference

The default M3 image installs the CPU PyTorch wheel. For an NVIDIA host with a
compatible container toolkit, set `ASA_TORCH_VERSION` and
`ASA_TORCH_INDEX_URL` to a PyTorch CUDA wheel compatible with the host and use:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

This overlay only requests GPU devices; it does not guarantee driver, CUDA,
PyTorch, or model compatibility. The present environment has no running Docker
Engine, so no image build or GPU execution has been verified.

## Hugging Face Spaces

The repository README front matter is prepared for a Gradio Space using
`apps/demo/app.py`; root `requirements.txt` installs only the demo UI
dependencies. Deploying the UI does not deploy module inference services. For
live mode, configure secure Space variables pointing at externally hosted M2,
M3, and M4 services. Do not add dataset audio or model weights to the Space
repository. The UI can start without those services and reports their
unavailability. No Space has been created or deployed.
