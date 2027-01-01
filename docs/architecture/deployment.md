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

### Custom M2 settings

By default the M2 container uses the settings packaged with M2. To use your own, add
the overlay `docker-compose.m2-config.yml`. It mounts one host directory read-only at
`/config/m2` and points `ASA_M2_CONFIG` inside the container at a file in it.

1. Put the YAML file and everything it refers to (`include:` files, inventory, mapping,
   lexicon) in one directory. Relative paths of these are resolved from the file that names
   them. `alignment.mfa.dictionary` is not: give its full `/config/m2/...` path.
   If one leads upward (`include: ../base.yaml`), choose the common parent directory.
   Absolute host paths and links out of the directory do not exist in the container.
2. In `.env`, set `ASA_M2_CONFIG_HOST_DIR` to that directory and, unless the file is
   `config.yaml`, `ASA_M2_CONFIG_FILE` to its path inside it, with forward slashes.
   Do not use `ASA_M2_CONFIG` for this: it names a file for a local `asa-m2`, and the
   overlay ignores it.
3. Render the result and check the mount and `ASA_M2_CONFIG` of `m2-api`:

   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.m2-config.yml config
   ```

4. Let M2 load the file. This starts a short-lived container, which exits with an error if
   the file, an include or a resource is missing or invalid:

   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.m2-config.yml run --rm --no-deps m2-api asa-m2 check
   ```

   The check does not cover options the service cannot use, because it always aligns
   through its MFA worker: `fine_tune`, `single_speaker`, `ignore_oovs`, `extra_args`,
   `mfa_root_dir`, `textgrid_cleanup: false` and `output_format: short_textgrid` under
   `alignment.mfa`. With one of them every alignment request fails and names the option.

5. Start the stack. To combine it with the GPU, add `-f docker-compose.gpu.yml` too:

   ```powershell
   docker compose -f docker-compose.yml -f docker-compose.m2-config.yml up --build
   ```

6. After a change to the file, no restart is needed: every request loads it again.
7. To go back to the packaged settings, leave the overlay out and recreate `m2-api`.

| Fault | Where it appears |
|---|---|
| `ASA_M2_CONFIG_HOST_DIR` unset or empty | `docker compose` stops and names the variable |
| The host directory does not exist | `config` does not check it. Docker Desktop creates it empty although the overlay forbids that, so the fault appears as a missing file (next row). Another Docker Engine may refuse to create the container |
| The file, an include or a resource is missing or invalid | Step 4, else the first alignment request (HTTP 422). `/health` does not check it |
| An option the MFA worker does not support | The first alignment request (HTTP 422) |

8. The service's own settings, such as the MFA worker address, are merged over yours and
   win. Alignment beams keep M2's defaults unless your file sets them.

The rendered configuration and M2's loading of such a directory have automated tests. The
mount was also tried by hand in containers on Docker Desktop for Windows (2027-01-01).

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
