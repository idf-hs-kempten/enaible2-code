# station

The GUI, inference and training share the station configuration, HTTP contract
and rules for request ordering, retries, disk space and GPU access. This package
uses Pydantic and the Python standard library.

| File | Contents |
|---|---|
| `config.py` | `StationConfig`, the schema of `station.toml` |
| `api.py` | request and response models of every endpoint |
| `retry.py` | capped exponential backoff with jitter |
| `clock.py` | `Stamp`, `BootCounter`: ordering without a trustworthy clock |
| `disk.py` | free space helpers |
| `gpu.py` | the two flock locks that keep inference and training apart on the GPU |

## station.toml

The inference service reads `/station/config/station.toml` on the workstation
and exposes it through `GET /config` and `PUT /config`. The GUI caches a local copy.
All sections are immutable and reject unknown keys. The loader rejects newer schema
versions and `save` writes atomically. See the [configuration reference](../../../../production-inference/docs/CONFIGURATION.md)
for individual fields.

Hardware wiring (GPIO pins, camera serial) lives in the GUI's configuration, so the traffic
light can show a fault while the workstation is unreachable.

The contract rules, the clock and the GPU lock protocol are described in
[docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md).
