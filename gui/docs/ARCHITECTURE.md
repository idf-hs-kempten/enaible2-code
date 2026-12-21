# Architecture

The GUI controls the camera, shaker and traffic light, maintains the local catalog
and communicates with production-inference over HTTP. It reaches the training service
through the `/training/*` proxy.

Camera access, inspections, health checks, traffic light control and uploads run on
separate threads. Qt signals deliver results to QML without blocking the GUI thread.

## Home screen state

The home page shows exactly one state, derived from the current situation on every event:

| State | Meaning |
|---|---|
| `checking` | an inspection runs |
| `fault` | GPIO, camera or workstation down, or the last inspection failed; never shown as NOK |
| `training` | training holds the workstation GPU; nothing is inspected |
| `poweroff` | the station is powering off |
| `starting` | the workstation is still booting |
| `ok` / `nok` | the last verdict, until the bag is taken off |
| `blocked` | the selected bag contains parts the active model does not know |
| `nobag` | no bag selected |
| `noplate` | the trigger cannot calibrate (plate not empty or not found) |
| `remove` | a bag lies on the plate but the station is not armed |
| `idle` | ready, waiting for a bag |

Precedence: `poweroff`, then `checking`, then a hardware fault, then `training`, then the rest.
A hardware fault on the station computer stays visible during training because it has to be
fixed before training ends.

No bag is selected after a start. Otherwise the trigger would inspect any bag placed after a
restart against a stale bill of materials. `noplate` and `remove` exist so the station never
waits silently: showing "Ready" while waiting for the bag to be taken off looks like a hang.

The traffic light follows the state: green OK, red NOK, orange for faults and anything that
means "wait" (no bag selected, training, inspection running). Lamps never blink. A fault is
never red, so it cannot be mistaken for NOK.

## Inspection

`core.inspection` runs one inspection on its own thread: create the session, capture, upload
each shot, decide. Only a `reject` decision becomes NOK. Network, server, camera errors and a
missing decision are faults.

A verdict belongs to the bag it was made for. If the bag is taken off before the verdict
arrives, the verdict is discarded, and placing a bag clears one that is still shown.

Shots are retried within a deadline with the same inspection id, shot index and image; the
server answers a repeated shot with the stored result. Server answers that need handling:

- `404 unknown_inspection`, `409 out_of_order`, `409 bundle_changed`: restart the inspection
  from shot 0 with a new id, up to `max_restarts` times.
- `409 decided`: fetch the stored decision.
- `409 training_running`: neither verdict nor fault; the home page shows training.

The sequencer (`core.sequencer`) starts with a still image. During each cycle it
captures frames while shaking, waits for the plate to settle and takes another still.
It waits for each still's result before shaking again. A decision stops the sequence
and switches off the shaker immediately. Tests use an injectable clock to skip delays.

## Trigger

`hardware.trigger` decides when a bag is placed, when the hand is gone and when the bag is
taken off. It counts dark pixels on the plate instead of using the mean brightness, because a
bag with few parts lowers the mean by less than the noise.

The plate moves: the shaker comes to rest in different places and the plate can be pushed by
hand, shift and tilt a few degrees. A window fixed in the image would then include the dark
joint next to the plate and the empty plate would never read as empty. So the measuring window
follows the plate in every measurement:

1. Coarse position: a frame of the calibrated plate size, bright inside and dark just outside.
2. Edges: from the plate center outward to the first dark pixel, with a robust line fit per
   edge, so tilt is allowed and single parts at the edge are ignored.
3. Window: the quadrilateral of the four lines, inset by `EDGE_INSET` samples.

The edges count as found when they span a plate of plausible size. Only a found plate can read
as empty; a bag over the edge falls back to the coarse frame and never reads as empty.

The trigger calibrates on an empty plate, either automatically on first use or
through **Settings → System → Calibrate empty bag tray**. It stores the plate size
and brightness in `<state_dir>/trigger.json` and sets the dark pixel threshold to
half the measured brightness. If the trigger cannot find the plate, it reports why
and keeps the previous calibration.

Measurements run every `poll_interval_s` on the green channel, every 4th pixel, in plate
coordinates:

- D: share of dark pixels in the window, in percent
- ΔD: change of D since the previous measurement
- N: during an inspection, share of pixels dark now but not at its start

`TriggerLogic` turns them into events, counting consecutive measurements rather than time:

| Event | Condition |
|---|---|
| present | D > `bag_pct` |
| gone | `empty_count` times: plate found and D < `bag_pct` / 2 |
| ready (start) | `start_count` times: D < `hand_pct` and ΔD below the stillness limit |
| hand (abort) | during an inspection, `abort_count` times: N > `hand_pct` |

`ready` comes once per placed bag. If nothing can start at that moment (no bag type selected,
workstation not ready, verdict still shown), the home page remembers it and starts as soon as
the display allows it, provided the bag still lies untouched. A bag placed while the settings
are open, for example by the teach-in, is not inspected on return: the page asks for it to be
removed.

The stillness check only applies before the start; during an inspection the shaker moves the
parts and only N counts. The worker reports `uncalibrated` and `calibrated` notices and logs
when the plate stays bright but its edges are not found.

## Shaker and GPIO

GPIO uses BOARD numbering and active-low relays. All outputs are switched off on start, exit
and crash (`install_safety_hooks`).

On the Jetson the shaker pin belongs to a helper process (`hardware.shaker_process`) that
loads only the standard library and Jetson.GPIO. A timer inside the GUI could not switch the
shaker off if the GUI hung. The helper takes `on <s>` and `off` on stdin, switches off by
itself after `s` seconds, and switches off and exits when stdin closes, the parent changes or
it gets a termination signal. It is stopped by closing stdin, then SIGTERM, and SIGKILL only
last, because a killed process leaves the pin at its last level.

A failed GPIO write marks the channel faulty; the traffic-light thread rewrites the wanted
levels every second until the hardware answers again.

## Camera

`hardware.camera` uses FLIR cameras through PySpin, or a dummy camera elsewhere. Frames are
RGB throughout. On JetPack 5 PySpin exists only for CPython 3.8 while the GUI runs on 3.10, so
the FLIR code (`hardware.pyspin_device`) stays 3.8-compatible and can run as a bridge process
that speaks one JSON line per request over stdin/stdout, followed by the raw frame bytes.

`CameraWorker` is the only thread that touches the camera. It reconnects forever with backoff.
No frame for `frame_timeout_s` is a camera fault followed by a reconnect. A driver call that
does not return cannot be interrupted in-process: the GUI switches the outputs off and exits,
and systemd restarts it. The bridge process is killed and restarted instead.

## Teach-in

`controllers.capture_controller` runs the "Teach new part" wizard:

1. `begin` reserves the class number. Numbers are never reused, even if the wizard is
   abandoned.
2. For each exemplar and placement the operator places the part and presses start. The shake
   sequence runs and every image is uploaded at once. The mask preview and detection count of
   the latest image are shown. An image whose largest box is too large for the classifier's
   canvas is deleted and shown as an error.
3. After a series every image is reviewed and kept or discarded. Only kept images count.
4. `finish` stores the part locally as untrained; the Training tab offers training.

"Add images" adds rounds of captures to an existing part. The part then needs training until
the active model was trained on exactly these captures (capture fingerprint).

The size limit is `TEACH_MAX_EXTENT_PX` (750 px, `enaible2_core.station.api`). The
classifier places every box unscaled on a 768 px reference canvas
(`train/conf/resolution/global-384.yaml`), so the length of a part stays a feature. At our
camera scale 750 px are about 33 mm of part length; a longer part cannot be taught, and one
of our part types (boxes up to 810 px) did not fit. For longer parts or a closer camera,
raise the reference canvas and the limit together and train from scratch.

Uploads belong to one wizard session. An answer that arrives after its session ended is
deleted on the workstation. If the workstation fails during a series, the first image fails
after its retry deadline and stops the series; uploaded images stay for review. Back is
always possible and interrupts pending retries.

Provisional uploads are journaled before the PUT (`core.capture_cleanup`) and released only
by an atomic catalog save, so an interrupted wizard can delete its captures after a restart.
Cleanup addresses single capture ids, never whole classes.

## Training

Training includes new and updated parts with enough images and existing parts with
complete captures. It starts from the factory model if available, or from ImageNet
weights. A job takes several hours. After a successful run the inference service
tries to activate the candidate. A failed smoke test leaves the current model active.

While a job waits or runs, inference releases the GPU. `core.training_lock` locks inspection,
teach-in and model changes; editing the catalog, viewing images and following the job stay
available. If training starts while a dialog is open, every call site handles
`409 training_running` with the same notice.

## Workstation link

`core.monitor` polls `/health` every `interval_s`, also while it fails, so the GUI notices the
workstation the moment it is back. When the service is ready it fetches the catalog on model
changes and the station config periodically. Both are cached on disk and used at boot, so the
GUI works with the last known settings while the workstation is down. During training it also
polls the job list for stage and remaining time.

`core.power` wakes the workstation with Wake-on-LAN while health polls fail. The MAC address is
taken from the ARP cache once the workstation has answered and kept for the next cold start.

**Shut down** pauses the monitor before requesting workstation shutdown through
`POST /station/poweroff`. Each `GET /health` would otherwise signal that the station
computer is back. During training, only the Jetson shuts down at first. The workstation
follows once training succeeds and the new model is active. Otherwise it stays on.
Workstation shutdown requires
[host support](CONFIGURATION.md#power-switch-the-workstation-off-and-on-with-the-jetson).

## Catalog

The catalog of parts and bags is a local SQLite database (`backend.services.sqlite_repository`).
The bundled master data is imported only into a new, empty database; after that the catalog
edited in the GUI is authoritative. A corrupt file is moved aside, never deleted, and the
catalog is rebuilt from the master data with a notice.

`core.catalog_mirror` uploads a copy to the workstation after every change (debounced) and
periodically. A freshly installed station computer compares with the workstation's copy first
and uploads nothing while they differ, so a new empty catalog cannot push out the backup of the
old one. After a corrupt catalog the copy is fetched, verified (checksum, `quick_check`,
tables, rows) and swapped in, but only if nothing changed since the rebuild. A healthy catalog
is never overwritten automatically.

## Part images

`controllers.part_images_controller` shows the workstation's captures of a part. Per capture
it caches a thumbnail (a 16:9 cut-out at a fixed scale, so parts compare by size) and the full
image with masks under `<state>/part-images/<class>/`. Capture ids are never reused, so cached
files never go stale. Files are written atomically and checked before use; only files of
captures the workstation no longer lists are removed. Parts without captures show the factory
sprites instead.

## Start notices

`controllers.notice_controller` shows one dialog with "OK" above all pages for: version
mismatches between GUI and workstation (incompatible answers block inspection, a different
release alone does not), a missing touch guard in kiosk mode, the result of an automatic model
activation (shown once per job), and inference warnings.

## Configuration

`config` holds only what belongs to this machine: server URL, GPIO pins, camera selection,
kiosk and directories. Station-wide settings are `StationConfig` on the workstation. GPIO
wiring stays local so the traffic light can show a fault while the workstation is unreachable.
Invalid entries in `gui.toml` fall back to their defaults and show a notice instead of stopping
the GUI. Sources and keys are listed in [CONFIGURATION.md](CONFIGURATION.md).

## Fake server

`client.fake_server` is an in-process fake of production-inference and training, plugged into
the client through `httpx.MockTransport`. All bodies are `enaible2_core.station.api` models,
so contract drift fails in the tests. It supports fault injection (`down`, `fail_next`,
`timeout_after_processing`, `restart`, `status`, training offline or broken), exclusive
training, automatic activation and the catalog mirror. By default it accepts a bag on the
second shot and rejects bags whose id ends in "7", so the development GUI shows both outcomes.
