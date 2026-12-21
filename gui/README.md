# gui

The station's touch interface (PySide6 and Qt Quick) controls the camera, shaker and
traffic light. It runs on the station computer and connects to the inference service
over the network.

Operators select a bag, place it on the tray and review the result and part counts.
Technicians teach new parts, start training jobs and manage models.

## Requirements

- Python 3.10 and [uv](https://docs.astral.sh/uv/); [just](https://github.com/casey/just)
  for the shortcuts below.
- For a real station: a FLIR camera with the Teledyne FLIR Spinnaker SDK and its
  `spinnaker-python` wheel (not included; download them from Teledyne FLIR), and relays
  for shaker and traffic light on the Jetson GPIO header.

The demo runs on x86-64 Windows and Linux with a dummy camera, mocked outputs, and
a simulated backend. It exercises the operator and technician workflows with
simulated inspection and training results. The Jetson deployment uses Linux for
the FLIR camera bridge, relay helper, and kiosk setup.

## Quick start

```bash
uv sync
just run                    # demo: fake backend, dummy camera, mock GPIO
just run-remote http://<workstation>:8000   # real inference, simulated hardware
```

A banner at the bottom of each page lists the simulated components. With the dummy
camera, tap **Start inspection** to inspect a bag. When connected to a real workstation, the GUI
disables teach-in to keep simulated images out of the training data.

On first launch the GUI imports the sample catalog (6 parts, 2 bags) from
`src/enaible2_gui/data/`. To use your own catalog or start empty, follow the
[deployment instructions](docs/DEPLOYMENT.md) before launching the GUI.
Change the default settings password (`0000`) on first use.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): threads, inspection sequence, trigger, caches, teach-in
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md): `gui.toml` and environment variables
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): installation on a Jetson, touch guard, camera, GPIO, catalog, troubleshooting

## Tests

```bash
just test                   # offscreen, no hardware
just smoke                  # load the main window and key workflows
```

Tests that exercise the Jetson camera bridge's process pipes, shaker helper, and
Linux installer commands are skipped on Windows. Run them under Linux for
coverage of those paths.

## License

GPL-3.0-only, see [LICENSE](LICENSE). The bundled fonts are licensed under the SIL Open
Font License (see their folders); the virtual keyboard style is derived from Qt
and also licensed under GPL-3.0.
Third-party components and their licenses are listed in [NOTICE](../NOTICE).
