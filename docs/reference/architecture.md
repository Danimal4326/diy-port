# Architecture

diy-port uses the Python suite role map established by diy-key. The product part is
`detect/`; the rest keeps transport, host access and runtime control separate.

## Roles

| Path | Responsibility |
|---|---|
| `diyport/core/` | Config, catalog data, environment files, process helpers |
| `diyport/protocol/` | Discovery, adoption HTTPS, ucp4 transport and ONVIF |
| `diyport/detect/` | Detector backends, motion, tracking, enrichment and replay |
| `diyport/host/` | Host statistics, runtime snapshots and activity |
| `diyport/targets/` | Instance and deployment targets |
| `diyport/orchestrator/` | Reporting, settings and the control client |
| `diyport/webui/` | Local console and page assets |
| `diyport/tests/` | Unit and integration tests |

Top-level `deploy/` holds the Docker, Linux and macOS assets. `tools/` holds
developer utilities. The Go `go-restreamer/` sidecar is product-specific and stays
outside the Python package.

## Import direction

`core/` does not import the domain or UI. `protocol/` and `detect/` may use
`core/`. `host/`, `targets/`, `orchestrator/` and `webui/` sit above the domain
packages. `run_all.py` is the composition root and starts the stage modules.

`diyport/protocol/ucp4/wire.py` is the one intentionally shared file: it is
byte-identical to `diykey/protocol/ucp4/wire.py`. The ucp4 client and action
catalogue remain device-specific because AI Port exposes a different RPC set.

## Product boundaries

- The detector stack is AI Port specific.
- ONVIF and the Go restreamer are AI Port specific.
- Discovery, adoption and ucp4 framing follow the shared protocol shape but use
  AI Port identity values and endpoints.
