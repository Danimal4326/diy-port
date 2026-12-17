# Configuration

Device identity, network mode, the console address and the detector live in
`diyport/aiport.cfg`. CLI flags override it, and `AIPORT_*` environment
variables override both for containers.

| Key | Default | Meaning |
| --- | --- | --- |
| `[identity] mac` | derived | 12 hex characters. Blank derives from the interface MAC |
| `[identity] name` | `AI Port` | Advertised name (`AIPORT_NAME`) |
| `[identity] platform` | `UVC AI Port` | Exact catalog model string |
| `[identity] discovery_platform` | `UP-AI-Port` | Discovery SKU; blank uses `platform` |
| `[identity] sysid` | `0xa5f1` | Hardware/model id |
| `[identity] guid` | fixed | AI Port SKU GUID, never random |
| `[identity] device_id` | generated | Persistent UUID; one per instance |
| `[network] iface` / `mode` / `ip` | auto / dhcp / - | Bind interface and addressing |
| `[console] host` / `port` | - / 7442 | Console to dial before adoption |
| `[hardware] detector` | auto | `auto`, `shared`, `remote`, `rknn`, `edgetpu`, `openvino`, `cpu` or `none` |
| `[hardware] detector_model` | per backend | Model path; blank uses `models/` |

## Common overrides

Detection: `AIPORT_DETECTOR`, `AIPORT_MODEL_PATH`, `AIPORT_MODELD_SOCKET`,
`AIPORT_MODELD_INPUT_SIZE`, `AIPORT_OBJ_THRESH`,
`AIPORT_HWDEC`, `AIPORT_FRAME_JPEG_FPS`, `AIPORT_ORT_PROVIDER`,
`AIPORT_OV_DEVICE`, `AIPORT_OV_CACHE_DIR`, `AIPORT_TICK_S`,
`AIPORT_DETECT_FPS`, `AIPORT_MOTION_GATE`, `AIPORT_REGIONS`,
`AIPORT_TRACKER`, `AIPORT_LENS_FILTER`, `AIPORT_SNAPSHOT_URL_GUARD`.

The `shared` backend discovers a local diy-inference daemon on `127.0.0.1:8090`,
`host.docker.internal:8090`, `inference:8090`, `diy-inference:8090` or `/run/diy-modeld.sock`. `auto`
prefers it when one is healthy, then falls back to the local accelerators. The
`remote` backend uses only `AIPORT_MODELD_URL`; set `AIPORT_MODELD_TOKEN` when
the daemon requires a token. It waits for the daemon when it is unavailable and
does not load a local detector unless `AIPORT_MODELD_FALLBACK=local` is set.
`AIPORT_MODELD_INPUT_SIZE` is the frame size ffmpeg decodes for a shared or
remote detector; it defaults to 640 and the daemon does its own letterboxing.

Enrichment: `AIPORT_VEHICLE_ATTRS`, `AIPORT_LPR`, `AIPORT_FACE`,
`AIPORT_FACES_DIR`, `AIPORT_FACES_SEEN_DIR`. Set `AIPORT_FACE_MODE=remote`
and/or `AIPORT_LPR_MODE=remote` to use the shared `/faces` and `/lpr`
endpoints; `AIPORT_FACE_MODELD_URL`/`AIPORT_LPR_MODELD_URL` default to
`AIPORT_MODELD_URL`, and their tokens default to `AIPORT_MODELD_TOKEN`. Remote
face and LPR wait for the shared service; set `AIPORT_FACE_FALLBACK=local` or
`AIPORT_LPR_FALLBACK=local` to load the local models when it is unavailable.

Host and operations: `AIPORT_HOST_STATS`, `AIPORT_STREAM_STALL_S`,
`AIPORT_RTSP_TIMEOUT_S`, `AIPORT_ADVERTISE_IP`, `AIPORT_CAMERA_CLOCK`,
`AIPORT_CLOCK_WALL_SKEW_MS`, `AIPORT_REFUSED_WARN_S`.

The old `AIPORT_BACKEND=auto|rknn|onnx` name is accepted; `onnx` means `cpu`.
`AIPORT_ORT_PROVIDER` defaults to `auto` and uses Core ML when onnxruntime
offers it.

## Web UI

`sysinfo_server.py` serves Activity, Services, Modules, Models and Settings on
`127.0.0.1:8090`. Every POST and log read needs `X-UI-Token`; status and stats
do not. The installer creates `diyport/instances/webui-token` at 0600. The full
catalog and HTTP API are in [webui.md](../how-to/webui.md).

## Orchestrator

Reporter and control variables are in
[Orchestrator reporting and control](../how-to/orchestrator.md).
