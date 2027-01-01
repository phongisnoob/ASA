# Deployment

## Docker Compose

The M2, M3, and M4 services have independent images and a shared temporary
work volume. M2 keeps the Python package environment separate from the MFA
Conda environment; M3 has a CPU-first PyTorch image; M4 is CPU-only. The Gradio
container is the only service published to the host, on `127.0.0.1` by default
(see [Network exposure](#network-exposure)).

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

### Network exposure

The demo has no authentication or TLS. It accepts audio uploads, and each
request uses model and CPU/GPU time, so Compose publishes it on the loopback
address only. Open it on the same machine at `http://127.0.0.1:7860`.

These are safer local defaults; they do not make the demo production-ready.

| Variable | Default | Meaning |
|---|---|---|
| `GRADIO_BIND_IP` | `127.0.0.1` | Host address the demo is published on; write IPv6 without brackets (`::1`) |
| `GRADIO_PORT` | `7860` | Host port |

An unset or empty variable uses the default. Malformed values, including an
address placed in `GRADIO_PORT`, make `docker compose` fail instead of widening
access. Check the result with `docker compose config`: the `demo` port should
show `host_ip: 127.0.0.1`.

`GRADIO_SERVER_NAME=0.0.0.0` is a different setting: the address Gradio listens
on *inside* the container. It must stay `0.0.0.0`, or Docker cannot forward the
published port to it. It does not by itself publish anything on the host.

The address depends on how the demo is started:

| Start | Gradio listens on | Reachable from |
|---|---|---|
| `docker compose up` | `0.0.0.0` in the container, set in `docker-compose.yml` | This machine, through `127.0.0.1` |
| `docker run` with the demo image | `0.0.0.0` in the container, set in the image | Whatever `-p` publishes; use `-p 127.0.0.1:7860:7860` |
| `python apps/demo/app.py` | `127.0.0.1`, unless `GRADIO_SERVER_NAME` is set | This machine |

The app never creates a Gradio share link: `GRADIO_SHARE` is ignored, because
such a link is public whatever the bind address is.

**Setting `GRADIO_BIND_IP` to another address is not access control.** With
`0.0.0.0`, `::` or a LAN address, anyone who can reach that address can use the
demo. On Linux, Docker's published ports also bypass `ufw` rules
([Docker documentation](https://docs.docker.com/engine/network/packet-filtering-firewalls/)).
For remote access, keep the default and put an authentication and
transport-security layer in front of `127.0.0.1:7860`, such as a reverse proxy
on the host with TLS and login, or an SSH tunnel:

```powershell
ssh -L 7860:127.0.0.1:7860 <user>@<demo-host>
```

Also restrict the host firewall, and decide who may access uploaded audio,
transcripts and exported results and when they are deleted; the demo does not
enforce that.

The loopback default does not cover these cases:

- Docker Engine older than 28.0.0: machines on the same local network segment
  can reach ports published on localhost
  ([Docker documentation](https://docs.docker.com/engine/network/port-publishing/)).
  Use 28.0.0 or later.
- A `GRADIO_BIND_IP` exported in the shell, which takes precedence over `.env`.
- Another Compose file. `docker-compose.override.yml` is loaded automatically,
  and its `ports` entries are added to the ones above; `-f`, `COMPOSE_FILE` and
  `network_mode: host` can also change what is exposed.
- Other users and programs on the same machine, which can open the port.
- `GRADIO_SERVER_NAME=0.0.0.0` set in the shell for a direct
  `python apps/demo/app.py` run, which then listens on all interfaces.

The M2, M3 and M4 services also have no authentication. They are reachable only
on the Compose network; do not publish their ports.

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
