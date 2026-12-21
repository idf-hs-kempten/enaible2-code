# GUI configuration

All developer parameters live in **[application.toml](../src/enaible2_gui/data/application.toml)**:
GUI and hardware settings at the top level, all station parameters under `[station.*]`. The GUI
always loads this bundled file as its base. `BPS_CONFIG_FILE` selects another TOML file on top
of it; an explicitly given path that does not exist is an error.

Generate the runtime files for the two machines:

```bash
uv run python -m enaible2_gui.export_config --output-dir deploy/generated
```

Optional: `--source <application.toml>`. The export validates independently of `.env` and
`BPS_*`. `gui.toml` goes to the Jetson, `station.toml` to the workstation. The generated
`gui.toml` is the station's: it sets `fullscreen = true` (kiosk), while `application.toml` stays
windowed for development runs. Do not edit generated files; change the source and export again.
`deploy/install.sh` creates `gui.toml` only on the first installation; an update keeps the
station's file (see DEPLOYMENT.md).

The runtime configuration is split over two machines:

| | Where | What | Changed via |
|---|---|---|---|
| **Local** (this document) | Jetson: `~/enaible2/config/gui.toml`, environment `BPS_*` | server URL, GPIO pins, camera selection, trigger, power-off/Wake-on-LAN, catalog mirror, kiosk, directories | edit the file, then `systemctl restart enaible2-gui`; updates keep it |
| **Station-wide** | workstation: `station.toml` (`enaible2_core.station.config.StationConfig`), `GET/PUT /config` | inspection sequence, teach-in, shaker timing, exposure, data log, evidence pool | administrator only: `station.toml` on the workstation or `enaible2-config` (see DEPLOYMENT.md). The GUI has no fields for these |

The GPIO wiring is local: the traffic light must be able to show a fault even when
the workstation is unreachable. The station-wide configuration and the class catalog are cached
on the Jetson (`<state_dir>/cache/*.json`, written atomically), so the last known values apply
when the Jetson starts while the workstation is off.

## Local settings

Sources, highest priority first: environment (`BPS_…`, nested with `__`, e.g.
`BPS_GPIO__SHAKER_PIN=23`, `BPS_SERVER__URL=http://…`), `.env` in the working directory, the TOML
file from `BPS_CONFIG_FILE` (the systemd unit sets `~/enaible2/config/gui.toml`; without the
variable `/etc/enaible2/gui.toml`), then `application.toml`.

An invalid entry in `gui.toml` does not stop the GUI: the entry is dropped, the built-in default
applies and a notice banner names it.

### General

| Field | Default | Meaning |
|---|---|---|
| `backend` | `remote` | `remote`: production-inference at `server.url`. `fake`: built-in fake server (development and smoke tests only) |
| `fullscreen` | `false` | full screen (station: `true`, set by the export) |
| `screen_width` / `screen_height` | `1366` / `768` | window size in windowed mode |
| `virtual_keyboard` | `auto` | `auto`, `always`, `never` |
| `state_dir` | `~/.local/state/enaible2-gui` | logs, caches, password, preview images, catalog database |
| `db_path` | `<state_dir>/catalog.db` | local SQLite catalog (parts, bags) |
| `data_dir` | package data `enaible2_gui/data` | `parts_master.json`, `packages_bom.json`, imported only at the very first start; afterwards the catalog is edited only in the GUI. A fresh catalog needs a new installation with an empty state directory |
| `log_level` | `INFO` | log file `<state_dir>/logs/gui.log`, rotating 10 × 10 MB, plus stderr/journal |
| `settings_password` | `0000` | initial settings password; hashed (scrypt) at the first start, afterwards only the hash counts. **Change it on first start** (Settings → System → Access) |
| `smoke` | `false` | load the UI, open every page once, quit (exit code 1 on QML errors) |
| `start_page` | `pages/HomePage.qml` | development aid |


### `[server]`

| Field | Default | Meaning |
|---|---|---|
| `url` | `http://localhost:8000` | production-inference on the workstation, e.g. `http://10.0.0.2:8000` on a direct cable link |
| `connect_timeout_s` | `3.0` | connection setup of every request |
| `read_timeout_s` | `10.0` | read timeout of small requests (health, catalog, lists) |
| `shot_timeout_s` | `10.0` | read timeout of one image (`PUT …/shots/{i}`) |
| `shot_deadline_s` | `20.0` | total time per image incl. idempotent retries; then a fault |
| `capture_timeout_s` | `60.0` | teach-in capture (`PUT /captures/{id}`) |
| `health_interval_s` | `1.0` | health poll, also while offline (no back-off) |
| `offline_after_failures` | `3` | consecutive failures before the connection counts as lost |
| `startup_grace_s` | `180.0` | after start, show "Starting up" instead of a fault for this long |
| `fault_hold_s` | `10.0` | minimum display time of a fault caused by a single inspection |

### `[camera]`

| Field | Default | Meaning |
|---|---|---|
| `backend` | `auto` | `auto`: PySpin in-process if importable, else (JetPack 5) the python3.8 camera bridge; on the Jetson without PySpin a camera fault, elsewhere the dummy camera. `pyspin`, `bridge`, `dummy` force one |
| `serial` | `""` | serial number of the FLIR camera; empty = first one found |
| `dummy_image_dir` | `""` | images the dummy camera shows as a bag; empty = `production-inference/data/real_bag_images` next to this repo if present, else synthetic frames |
| `max_grab_failures` | `10` | consecutive grab errors before the camera is reconnected |
| `frame_timeout_s` | `5.0` | camera watchdog: no new frame for this long → camera fault (orange) and reconnect. If a grab itself hangs, the in-process PySpin case exits the GUI (systemd restarts it); the bridge ends its own process |
| `open_timeout_s` | `30.0` | opening/closing may take this long before the driver counts as hung |
| `pixel_format` | `BayerRG8` | sensor format; debayered with Spinnaker's ImageProcessor |
| `bridge_python` | `/usr/bin/python3.8` | interpreter of the camera bridge (JetPack 5) |
| `bridge_site_dir` | `""` | cp38 PySpin + numpy for the bridge; empty = `<prefix>/pyspin38` next to the venv |

Exposure, gain, fps, grab timeout and JPEG quality are station-wide (`[camera]` in `station.toml`).

### `[gpio]`

| Field | Default | Meaning |
|---|---|---|
| `backend` | `auto` | `auto`: Jetson.GPIO if importable, else a mock (reported as a fault on the Jetson); `jetson`, `mock` |
| `shaker_pin` | `23` | BOARD pin, shaker relay |
| `red_pin` | `31` | traffic light red |
| `orange_pin` | `40` | traffic light orange |
| `green_pin` | `32` | traffic light green |
| `active_low` | `true` | relays switch on LOW |
| `shaker_guard_s` | `0.5` | watchdog: the shaker is forced off after `shaker.duration_s` + this value. On the Jetson a separate shaker process switches off by itself even if the GUI hangs |

Traffic light: off = ready · orange = starting up / inspection running · green = OK · red = not OK ·
**orange steady = fault** (error, connection lost; never red, so never confused with NOK). No lamp
blinks. All outputs go off on quit, SIGTERM/SIGINT/SIGHUP, `atexit` and via `ExecStopPost`.

### `[trigger]` (automatic inspection)

The trigger (`hardware/trigger.py`) measures the percentage of dark pixels on the
bright plate in the bag tray. The measuring window follows the plate as it moves or
tilts. Counters track consecutive measurements.

| Field | Default | Meaning |
|---|---|---|
| `poll_interval_s` | `0.1` | measuring interval (10 measurements/s on the newest frame) |
| `stale_frame_s` | `2.0` | older frames never trigger |
| `bag_pct` | `0.5` | a bag lies on the plate when more than this % of the plate is dark; "removed" below half of it. Also under Settings → System |
| `hand_pct` | `50.0` | a hand is in the picture from this %: no start before, abort during the inspection (newly dark pixels against the start). Also under Settings → System |
| `still_delta_pct` | `1.0` | still: the dark pixel ratio changes by less than this many percentage points per measurement (only before the start) |
| `start_count` | `5` | consecutive measurements "no hand and still" until the start (0.5 s) |
| `abort_count` | `3` | consecutive measurements "hand in the picture" until the abort (0.3 s) |
| `empty_count` | `3` | consecutive measurements below the off threshold until "bag removed" (0.3 s) |

The defaults are tuned for our setup; check them against your plate and lighting with the live
values under Settings → System.

"Dark" means darker than half the brightness of the empty plate. The calibration is stored
together with thresholds changed in the GUI in `<state_dir>/trigger.json` (default
`~/.local/state/enaible2-gui/trigger.json`); thresholds set there take precedence over the TOML.
It holds the brightness and size of the empty plate, but no fixed window.

The GUI calibrates automatically on first use, after a change in image size or when
the saved calibration is obsolete. To recalibrate, empty the tray and select
**Settings → System → Calibrate empty bag tray**. If calibration fails, the GUI
keeps the previous settings. Without a valid calibration, the home screen shows
"Trigger not ready".

In the "Trigger" section the "Bag tray" row shows
- "found, tilt …°": the plate edges are found; only then can the plate count as empty.
- "edges covered": a bag or a hand lies over the edge.

On an empty plate, the dark pixel ratio should stay near 0% at every shaker position.
While the plate is empty and still, the trigger adjusts to gradual changes in lighting.

Whether inspections start automatically is station-wide (`inspection.auto_trigger`);
`inspection.trigger_delay_s` is no longer used by the trigger and stays in the schema only for
compatibility. Manual start/abort buttons appear only with the fake backend.

### `[power]` (switch the workstation off and on with the Jetson)

| Field | Default | Meaning |
|---|---|---|
| `shutdown_workstation` | `true` | "Shut down" first tells the workstation (`POST /station/poweroff`, at most 3 s), then powers off the Jetson. Without a training run the workstation powers off too; during training it stays on and powers off after the run. If the workstation is unreachable, the Jetson powers off anyway. `false`: Jetson only. The workstation side needs a host unit that is not part of this repository (see production-inference `PROD_POWER_DIR`); without it `POST /station/poweroff` answers `503` and only the Jetson powers off |
| `wake_on_lan` | `true` | while the workstation does not answer, send a Wake-on-LAN packet to UDP port 9 |
| `mac` | empty | MAC address of the workstation. Empty: learned from the ARP cache once it has answered, stored in `<state_dir>/workstation_mac.txt` |
| `broadcast` | empty | packet target. Empty: broadcast address of the Jetson interface in the workstation's network, plus `255.255.255.255` |
| `wake_interval_s` | `1.0` | repeat interval while the workstation is unreachable (at least 1 s) |

Only the "Shut down" button switches the workstation off; a reboot or update of the Jetson leaves
it running. The systemd unit sets `ENAIBLE2_STATION=1`; without it (development runs) and with
the fake backend, "Shut down" only quits the GUI and powers nothing off.

Whether the packet wakes the workstation depends on its BIOS (Wake on LAN enabled, ErP off)
and network card. To keep the workstation off for maintenance while the Jetson runs, set
`wake_on_lan = false` or switch the Jetson off first.

### `[backup]` (catalog mirror on the workstation)

| Field | Default | Meaning |
|---|---|---|
| `mirror` | `true` | mirror `catalog.db` to the workstation (`PUT /catalog/mirror`) and restore a corrupt catalog from there. `false`: neither; a corrupt catalog is only rebuilt from the catalog files |
| `mirror_debounce_s` | `30.0` | upload this long after the last catalog change |
| `mirror_interval_s` | `21600.0` | also once after start and then at this interval of uptime (6 h, monotonic clock) |

Failed uploads are retried after 30 s, doubling up to 10 min; status and errors appear in
Settings → Overview. See DEPLOYMENT.md for restoring by hand.

## Station parameters

With the fake backend the values come from `[station.*]` in `application.toml`
(`BPS_STATION_CONFIG_FILE` can name a separate station file). In production the workstation
provides them via `GET /config`; the local `[station]` section does not override them. Field
descriptions: `StationConfig` in enaible2-core and the production-inference documentation.

Evidence pool defaults: `w_out = 0.01`, `accept_at = 0.9` (early accept on a still image),
`final_at = 0.55` (after the last image), false-accept targets `accept_target = 0.00025` and
`final_target = 0.0004` (training warns when a model misses them). These are tuned for our setup;
re-tune them on your data. Early accept applies only to still images. The fake server simulates
results and does no real calibration.
