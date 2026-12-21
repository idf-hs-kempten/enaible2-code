# Deploying the GUI to the Jetson

The GUI runs natively on a Jetson Orin (aarch64, CPython 3.10) at the inspection station, on
**JetPack 5** (Ubuntu 20.04) and **JetPack 6** (Ubuntu 22.04). The FLIR camera
(Spinnaker/PySpin), the shaker and the traffic light (relays via Jetson.GPIO) are attached to the
Jetson. Inference (production-inference, with production-training behind it) runs on a
workstation in the LAN. The Jetson needs **no internet access**.

```
Jetson (GUI, camera, GPIO)  ── LAN, static IP ──  workstation :8000 (inference + /training/*)
e.g. 10.0.0.1                         e.g. 10.0.0.2 (direct cable link)
```

| | JetPack 6 (Ubuntu 22.04) | JetPack 5 (Ubuntu 20.04) |
|---|---|---|
| GUI Python | system `python3.10` | bundled CPython 3.10 (uv) in `~/enaible2/app/python310` |
| Camera (PySpin) | in the GUI process (cp310) | **camera bridge**: separate process under `/usr/bin/python3.8` with cp38 PySpin from `~/enaible2/app/pyspin38` |

FLIR ships PySpin for the glibc 2.31 of Ubuntu 20.04 only for CPython 3.8 (the cp310 wheel needs
GLIBC 2.32). The bridge (`hardware/pyspin_device.py`) runs the same PySpin logic in a python3.8
process and passes debayered RGB frames through a pipe; if it hangs or exits, the camera worker
reconnects as after an unplugged cable. With `[camera] backend = "auto"` the GUI picks the bridge
by itself when in-process PySpin fails on aarch64 (force it with `"bridge"`, interpreter:
`bridge_python`).

The GUI and workstation can start in either order. If the connection drops, the GUI
shows a status message and retries every second.

## 1. Camera driver (Spinnaker SDK)

The Spinnaker SDK and the `spinnaker-python` (PySpin) wheel are proprietary and **not included**.
Download both for your platform from Teledyne FLIR (Spinnaker SDK for arm64/Ubuntu, matching
Python wheel), then either:

- pass them to the bundle build (`SPINNAKER_WHEEL`, `SPINNAKER_WHEEL_CP38`, `SPINNAKER_SDK_DIR`,
  see below), so `install.sh` installs them, or
- install them yourself: install the SDK packages (`.deb`, FLIR's `install_spinnaker_arm.sh`),
  then the wheel into the GUI environment, and check the import:

  ```bash
  uv pip install <spinnaker_python-…whl>                        # development checkout
  ~/enaible2/app/venv/bin/python -m pip install <spinnaker_python-…whl>   # installed station
  ~/enaible2/app/venv/bin/python -c "import PySpin"
  ```

  JetPack 5 bridge: `python3.8 -m pip install --target ~/enaible2/app/pyspin38 <cp38 wheel> numpy==1.24.4`.

Without PySpin a development PC uses the dummy camera; on the Jetson the camera shows as a fault
(orange).

## 2. Build the bundle (online machine)

```bash
cd gui                          # enaible2-core next to it (../core, or set ENAIBLE2_CORE)
SPINNAKER_WHEEL=… SPINNAKER_SDK_DIR=… bash deploy/build_wheelhouse.sh dist/jetson-bundle
# or: just wheelhouse
```

Requires `uv` with network access. The script builds the `enaible2-core` and `enaible2-gui`
wheels, downloads all dependencies pinned in `uv.lock` as aarch64/cp310 binary wheels, builds
`Jetson.GPIO` (sdist only) into a wheel, fetches a standalone CPython 3.10 for aarch64, adds the
Spinnaker files you provided and writes `SHA256SUMS`. All Spinnaker variables are optional:

| Variable | Content |
|---|---|
| `SPINNAKER_WHEEL` | `spinnaker_python-…-cp310-cp310-linux_aarch64.whl` (JetPack 6) |
| `SPINNAKER_WHEEL_CP38` | `spinnaker_python-…-cp38-cp38-linux_aarch64.whl` (JetPack 5 bridge) |
| `SPINNAKER_SDK_DIR` | directory with `spinnaker-<version>-arm64-pkg.<20.04\|22.04>.tar.gz` |
| `RELEASE_JSON` | optional release stamp (`{"version": "…"}`) shown under Settings → Overview |

Copy the whole output directory to the Jetson (USB stick or rsync).

## 3. Prepare the Jetson

1. Flash JetPack, create a kiosk user (e.g. `station`) and enable **autologin** into the
   graphical session. Disable screen saver and power saving.
2. Qt ≥ 6.5 needs `libxcb-cursor0`. Without it the GUI starts without a window and the journal
   shows `Could not load the Qt platform plugin "xcb"`.
3. **Static IP** on the link to the workstation, for example:

   ```bash
   sudo nmcli con mod "Wired connection 1" ipv4.method manual \
        ipv4.addresses 10.0.0.1/24 ipv4.gateway "" ipv4.dns ""
   sudo nmcli con up "Wired connection 1"
   ping 10.0.0.2        # workstation
   ```

## 4. Install (offline)

```bash
cd <bundle>
sudo bash deploy/install.sh --user station        # installs under ~station/enaible2
sudo reboot
```

The touch guard for the running GNOME desktop is the default; it takes effect after a new login
to the graphical session or a reboot. On a development device without a GNOME session install
with `--no-kiosk`; otherwise `install.sh` stops with "touch guard not set up".

Options: `--user` (default: the user calling `sudo`), `--prefix` (default `~/enaible2/app`),
`--skip-spinnaker`, `--replace-gui-toml`, `--no-kiosk`. `install.sh` checks all checksums, then

- installs the Spinnaker packages from the bundle if present (skip with `--skip-spinnaker`),
- creates the groups `gpio` and `flirimaging`, adds the user and installs the udev rules,
- creates `~/enaible2/app/venv` and installs **only from the wheelhouse**; `enaible2-gui` and
  `enaible2-core` are always reinstalled and verified file by file,
- writes the release stamp `~/enaible2/app/RELEASE.json` (only if the bundle has one),
- installs the maintenance tools `enaible2-export` and `enaible2-config` to `~/enaible2/app/bin`,
- creates `~/enaible2/config/gui.toml` from the bundle if missing and keeps an existing one
  (`--replace-gui-toml` replaces it and keeps one `gui.toml.bak-<previous release>`),
- sets up the touch guard (see below; not with `--no-kiosk`),
- installs and starts `enaible2-usbfs.service` (sets `usbfs_memory_mb` to 1000, as Spinnaker
  needs) and `enaible2-gui.service`.

Reboot once afterwards so group memberships and udev rules apply. Running `install.sh` again with
a newer bundle updates the GUI; local state (catalog, password, caches, logs under
`~/.local/state/enaible2-gui`) is kept.

### Touch guard and maintenance on the GNOME desktop

The normal GNOME X11 session stays as it is. `install.sh` installs the shell extension
`enaible2-touch-guard@enaible2.local` and an autostart helper (`deploy/configure_kiosk.py`,
`enaible2_gui.tools.desktop_session`). Supported are GNOME 3.36/3.38/40/41/42 (JetPack 5/6). The
existing autologin and session choice stay; Wayland is not switched off system-wide, but the
station must use an X11 session.

While the inspection software has the focus, the extension blocks the touch gestures of the GNOME
stage, in particular swiping out of full screen and switching to other applications. Touch inside
the UI works as before. At login the helper enables user extensions for the kiosk user
(`disable-user-extensions` = `false`; JetPack images ship `true`, and then GNOME loads no
extension at all), checks over D-Bus that the extension is loaded and then hands the graphical
session over to the GUI service. If that fails, it hands the session over anyway, marked as
unprotected; if no handover comes at all (helper not started, GNOME hangs), the service starts
the GUI after 90 s with its own display settings. In both cases the GUI shows the start notice
"Touch guard not active": a missing touch guard costs the protection, never the inspection.

The touch guard also keeps JetPack's power-mode indicator (`nvpmodel_indicator`) from starting
for the kiosk user. Otherwise, from a module temperature of about 70 °C, the indicator puts the
notice "Caution - Hot surface. Do not touch." over the GUI. `install.sh` writes
`~/.config/autostart/nvpmodel_indicator.desktop` with `Hidden=true` for that. The system file
under `/etc/xdg/autostart` and the kernel's `hot-surface-alert` (still in `dmesg`) stay unchanged.
Since the notice no longer appears on screen, put a "hot surface" warning label on the housing.

Keyboard maintenance stays open: Alt+Tab, Super and minimizing by keyboard still work,
and local consoles are not locked. With a keyboard you can switch to the desktop. This is a guard
against accidental touch operation, not an access control against people with a keyboard or
administrator access. During a GUI crash the desktop can be reachable for a moment.

For maintenance, select **Settings → System → Maintenance → Exit to desktop**.
The GUI stops the GPIO outputs and local background services before closing.
Both computers stay on and training continues. Access requires the settings
password. Alt+Tab leaves the GUI running in the background.

The maintenance exit uses exit code 64; `RestartPreventExitStatus=64` in the unit suppresses the
automatic restart for exactly that case. Crashes, other exits and watchdog failures still restart.
To start the GUI again:

```bash
sudo systemctl start enaible2-gui.service
```

or choose **Start inspection software** in the GNOME menu (administrator approval via polkit).
After a reboot of the Jetson the enabled service starts again as well. SSH, network, firewall and
user rights are not changed.

The changed files are backed up under `/var/lib/enaible2-desktop-guard`. To undo the touch guard
from a bundle:

```bash
sudo ~station/enaible2/app/venv/bin/python deploy/configure_kiosk.py --restore
sudo reboot
```

Every update sets up the touch guard again (idempotent). On the Jetson, check swiping from all
edges, app switching by touch, Alt+Tab, Super, the maintenance button, the manual restart, the
camera image, the on-screen keyboard and power-off. The automated tests simulate the GNOME
signals; they do not replace this check with a real shell and touch screen.

Background: GNOME implements leaving full screen as a
[touch action in windowManager.js](https://github.com/GNOME/gnome-shell/blob/3.36.9/js/ui/windowManager.js#L914);
[systemd.service](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html)
describes the exception from the automatic restart.

### Catalog files

The GUI imports `parts_master.json` and `packages_bom.json` (see `data_dir`) **only at its very
first start** (empty `catalog.db`). Afterwards the catalog edited in the GUI is authoritative; an
update does not change it and deleted parts and bags stay deleted. The bundled files are a small
example catalog; replace them with your own before the first start, or create parts and bags in
the GUI. Format (`schema_version` 1; `part_number` in a component is an optional cross-check):

```json
{"schema_version": 1, "updated_at": "2026-01-01T00:00:00+00:00",
 "parts": [{"class_number": 0, "part_number": "100-001", "description": "M3x6 cylinder head screw"}]}

{"schema_version": 1, "updated_at": "2026-01-01T00:00:00+00:00",
 "packages": [{"p_number": 1, "article_number": "1001", "description": "Screw kit M3 short",
               "components": [{"class_number": 0, "part_number": "100-001", "quantity": 4}]}]}
```

Article numbers are 1–8 digits without a leading zero; class numbers, part numbers, article
numbers and P numbers must be unique. To start with an empty catalog, use files with empty
`parts` and `packages` lists.

A catalog built from the catalog files again needs a new installation with an empty state
directory (`~/.local/state/enaible2-gui`); `install.sh` never rebuilds it.

### Startup errors

- **Invalid `gui.toml`:** the GUI starts anyway; invalid entries take the built-in default and a
  banner names them until "OK" is pressed.
- **Corrupt `catalog.db`:** moved aside (never deleted) and rebuilt from the catalog files. As soon
  as the workstation answers, the GUI restores the newest catalog mirror from there, unless
  something was changed in the meantime. A banner explains what happened.
- **Any other startup error** (e.g. invalid catalog files at the first start, UI fails to load):
  an emergency screen with the error text and an **orange traffic light**. The process keeps
  running (no restart loop); "Retry" exits and systemd restarts it. Details:
  `journalctl -u enaible2-gui | grep -A20 "Emergency screen"`.

### Catalog mirror on the workstation

The GUI mirrors `catalog.db` to the workstation (`PUT /catalog/mirror`, newest 3 versions kept
there) 30 s after the last change, once after start and every 6 h of uptime (`[backup]`). Status
appears in Settings → Overview ("Catalog backup"). The settings password, `gui.toml` and preview
images are not mirrored.

Only a corrupt catalog is restored automatically. A freshly installed Jetson that finds a
different catalog on the workstation does not upload (overview: held) until someone changes
something, so the fresh catalog does not push the backup out. To restore by hand (from the
Jetson, `<workstation>` as in `[server] url`):

```bash
S=~<gui-user>/.local/state/enaible2-gui
curl -fsS -D mirror.h -o catalog.db http://<workstation>:8000/catalog/mirror
grep -i x-mirror mirror.h; sha256sum catalog.db                # checksums must match
python3 -c "import sqlite3,sys; print(sqlite3.connect(sys.argv[1]).execute('PRAGMA quick_check').fetchone()[0])" catalog.db   # must print "ok"
sudo systemctl stop enaible2-gui
for f in "$S"/catalog.db "$S"/catalog.db-journal "$S"/catalog.db-wal "$S"/catalog.db-shm; do
  [ -e "$f" ] && sudo mv "$f" "$f.before-restore-$$"
done
sudo install -m 0644 -o <gui-user> -g "$(id -gn <gui-user>)" catalog.db "$S"/catalog.db
sudo systemctl start enaible2-gui
```

## 5. Configuration

The first installation creates `~/enaible2/config/gui.toml` from the bundle; updates keep it
(section 4). Check at least the server URL:

```toml
[server]
url = "http://10.0.0.2:8000"
```

All fields: [CONFIGURATION.md](CONFIGURATION.md). Station-wide values (shaking, image counts,
evidence pool, exposure, log) live in `station.toml` on the workstation; change them there or
with `enaible2-config show|preview|set section.key=value`.

## 6. Service

```bash
systemctl status enaible2-gui
journalctl -u enaible2-gui -f
tail -f ~station/.local/state/enaible2-gui/logs/gui.log    # rotating log file (10 × 10 MB)
sudo systemctl restart enaible2-gui
```

The unit (`deploy/enaible2-gui.service`) runs as the kiosk user on `DISPLAY=:0`, `Type=notify`
with `WatchdogSec=60` (a hung UI is restarted), `Restart=always`, `RestartSec=3`. After every exit
`ExecStopPost` switches shaker and traffic light off (`python -m enaible2_gui.tools.outputs_off`).

## 7. First start

1. The traffic light goes **orange** ("Starting up") until the workstation answers.
2. Open the settings with the default password `0000` and **change it immediately**
   (Settings → System → Access). It is stored hashed in
   `~/.local/state/enaible2-gui/gui_state.json`.
3. Check **Settings → Overview**. On a fresh station, [inference needs a first model](../../production-inference/docs/DEPLOYMENT.md#3-first-start).
   Once the model is active, all rows should be green.
4. Settings → System: run the traffic light test and the shaker test. Leave the plate empty at
   the first start; the GUI calibrates the empty plate by itself. Under Settings → System →
   Trigger, check that the dark pixel ratio is near 0% and the plate status is "found". Check
   the bag and hand thresholds with your smallest bag and a hand over the plate.

## 8. Exporting data

`enaible2-export <mounted stick>` (or `ENAIBLE2_EXPORT_TARGET=<mount point>`) writes all teach-in
captures and the inspection log with images to a removable medium and verifies them there.
`--only captures|log`, `--since-seq <n>` for an incremental log, `--any-target` for targets that
are not USB sticks.

Each run writes a new folder `enaible2-export-<release>-<n>` with `captures.zip`, `log.zip`,
`EXPORT.json` and `SHA256SUMS`. The captures exist only on the workstation, so this export is
their backup. Space is checked before writing, downloads are throttled (`--max-mb-s`) so
inspection keeps its disk bandwidth, and everything is re-read from the stick and verified.
Exit codes: 0 done, 1 usage or target, 2 workstation or transfer, 3 space, 4 verification.
Inspection keeps running during the export. Unplug the stick only after "Done".

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| No window, service running | check `DISPLAY`/`XAUTHORITY` in the unit, autologin, `libxcb-cursor0` |
| "Camera fault: PySpin not available: …" | Spinnaker SDK or wheel missing (section 1); `python -c "import PySpin"` in the venv |
| "Camera fault: No FLIR camera found" | USB3 cable, group `flirimaging`, udev rule, `cat /sys/module/usbcore/parameters/usbfs_memory_mb` = 1000 |
| "Camera bridge not responding / exited / cannot start" (JetPack 5) | `/usr/bin/python3.8` present? cp38 PySpin + numpy in `bridge_site_dir`? |
| Incomplete frames / aborts | usbfs buffer too small, unpowered USB hub |
| Overview: "Jetson.GPIO not available" or "GPIO initialization failed" | group `gpio`, udev rule, reboot; `python -c "import Jetson.GPIO"` |
| "Shaker control exited" | the shaker helper process died; it is restarted after about 2 s |
| Permanently "Starting up" / fault | `curl http://<workstation>:8000/health` from the Jetson; IP, cable, workstation firewall |
| Workstation does not wake up | `journalctl -u enaible2-gui \| grep Wake-on-LAN`; MAC unknown → start once with the workstation running or set `[power] mac`; otherwise check its BIOS (Wake on LAN on, ErP off) |
| GUI restarts, journal "Camera driver hung … restarting the GUI" (exit code 3) | a PySpin call did not return: check USB3 cable/hub, usbfs buffer, power-cycle the camera. A single restart is intended |
| Traffic light inverted | relays not active-low → `[gpio] active_low = false` |
| Settings password forgotten | delete `~/.local/state/enaible2-gui/gui_state.json`; the next start uses `settings_password` (default `0000`) again; change it right away |
| Home page "Remove bag" although the plate is empty | Settings → System → Trigger, row "Bag tray": if it says "edges covered" or the state is "Plate bright, edges not found", clean the plate in the bag tray. If that does not help, empty the tray and select "Calibrate empty bag tray". The log then says "edges not found" with the position |
| Home page "Trigger not ready" | the trigger finds no empty plate to calibrate: remove the bag, clean the plate in the bag tray, check the lighting; calibration then runs by itself (log "Trigger calibrated") |
| Automatic inspection starts too early or fails to start | In Settings → System → Trigger, select "Calibrate empty bag tray" with the tray empty. Check that the plate is found and the dark pixel ratio is near 0%. For a missed bag, set the bag threshold below its dark pixel ratio. For a false hand detection, raise the hand threshold above the displayed score. For persistent motion, check lighting and vibration before raising `[trigger] still_delta_pct`. |
