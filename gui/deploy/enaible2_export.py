#!/usr/bin/env python3
"""enaible2-export: copy teach-in captures and the inspection log to a USB stick.

    enaible2-export /media/<user>/<stick>
    enaible2-export --only captures /media/<user>/<stick>
    enaible2-export --since-seq 41234 /media/<user>/<stick>

Output, verification and exit codes are described in docs/DEPLOYMENT.md (Exporting data).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from enaible2_cli import DEFAULT_CONFIG, EXIT_USAGE, Abort, say, server_url

EXIT_SERVER, EXIT_SPACE, EXIT_VERIFY = 2, 3, 4
CHUNK = 1 << 20
MARGIN = 200 * 1000 * 1000
"""Space that must stay free on the stick (file system metadata, EXPORT.json)."""


def release_version(script: Path) -> str:
    """Version from <prefix>/RELEASE.json (written by install.sh); file-name-safe characters only."""
    stamp = script.resolve().parent.parent / "RELEASE.json"
    try:
        version = str(json.loads(stamp.read_text(encoding="utf-8")).get("version") or "")
    except (OSError, ValueError):
        return "unknown"
    return re.sub(r"[^A-Za-z0-9._-]", "", version) or "unknown"


def mount_point(path: Path) -> Path:
    path = path.resolve()
    while not os.path.ismount(path):
        path = path.parent
    return path


def mount_device(point: Path, mounts: str = "/proc/mounts") -> str | None:
    try:
        lines = Path(mounts).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    found = None
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[1].replace("\\040", " ") == str(point):
            found = parts[0]
    return found


def removable(device: str, sys_block: Path = Path("/sys/block")) -> bool:
    """``/dev/sdb1`` → /sys/block/sdb: ``removable`` = 1 or attached to the USB bus."""
    name = Path(os.path.realpath(device)).name
    for block in sys_block.iterdir() if sys_block.is_dir() else []:
        if name == block.name or (block / name).exists():
            try:
                if (block / "removable").read_text().strip() == "1":
                    return True
            except OSError:
                pass
            return "/usb" in os.path.realpath(block / "device")
    return False


def check_target(target: Path, *, any_target: bool) -> Path:
    if not target.is_dir():
        raise Abort(EXIT_USAGE, f"{target} is not a directory (stick mounted?)")
    point = mount_point(target)
    if not any_target and point == Path("/"):
        raise Abort(EXIT_USAGE, f"{target} is on the Jetson's system storage, not on a stick")
    if not os.access(target, os.W_OK):
        raise Abort(EXIT_USAGE, f"{target} is not writable")
    if any_target:
        return point
    device = mount_device(point)
    if device is None or not device.startswith("/dev/") or not removable(device):
        raise Abort(
            EXIT_USAGE,
            f"{point} ({device or 'unknown'}) is not a removable medium (USB). Use --any-target "
            "for other targets.",
        )
    return point


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def next_folder(target: Path, release: str) -> Path:
    prefix = f"enaible2-export-{release}-"
    numbers = [0]
    for entry in target.iterdir():
        if entry.name.startswith(prefix) and entry.name[len(prefix) :].isdigit():
            numbers.append(int(entry.name[len(prefix) :]))
    n = max(numbers) + 1
    while True:
        folder = target / f"{prefix}{n}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            n += 1


def get_json(url: str, timeout: float = 15.0) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as answer:
            return json.loads(answer.read())
    except urllib.error.HTTPError as error:
        body = error.read()[:500].decode("utf-8", "replace")
        raise Abort(EXIT_SERVER, f"{url}: HTTP {error.code} {body}") from error
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise Abort(EXIT_SERVER, f"{url}: workstation not reachable ({error})") from error


def download(
    url: str,
    target: Path,
    *,
    max_bytes_s: float,
    retries: int,
    space_left: Callable[[], int],
    progress: Callable[[int], None],
) -> int:
    """Download ``url`` to ``<target>.part`` and return its size; renamed only after verification."""
    part = target.with_name(target.name + ".part")
    last_error: BaseException | None = None
    for attempt in range(1, retries + 2):
        if attempt > 1:
            say(f"  Connection lost ({last_error}); attempt {attempt} of {retries + 1}")
            time.sleep(min(30, 2**attempt))
        written = 0
        check_at = 64 * CHUNK
        started = time.monotonic()
        try:
            with urllib.request.urlopen(url, timeout=120) as answer, part.open("wb") as out:
                while True:
                    block = answer.read(CHUNK)
                    if not block:
                        break
                    out.write(block)
                    written += len(block)
                    if written >= check_at:
                        check_at = written + 64 * CHUNK
                        out.flush()
                        if space_left() < MARGIN:
                            raise Abort(EXIT_SPACE, f"Stick full after {written / 1e9:.2f} GB")
                        progress(written)
                    if max_bytes_s > 0:
                        ahead = written / max_bytes_s - (time.monotonic() - started)
                        if ahead > 0:
                            time.sleep(ahead)
                out.flush()
                os.fsync(out.fileno())
            return written
        except Abort:
            part.unlink(missing_ok=True)
            raise
        except urllib.error.HTTPError as error:
            part.unlink(missing_ok=True)
            body = error.read()[:500].decode("utf-8", "replace")
            raise Abort(EXIT_SERVER, f"{url}: HTTP {error.code} {body}") from error
        except OSError as error:  # URLError, lost connection, I/O error on the stick
            if error.errno == 28:  # ENOSPC
                part.unlink(missing_ok=True)
                raise Abort(EXIT_SPACE, f"Stick full ({error})") from error
            last_error = error
    part.unlink(missing_ok=True)
    raise Abort(EXIT_SERVER, f"{url}: not downloaded after {retries + 1} attempts ({last_error})")


def drop_cache(path: Path) -> None:
    """Drop the file's page cache so verification really reads from the stick."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_captures(path: Path) -> dict[str, Any]:
    """CRC of all entries, sha256 of every file against manifest.json and SHA256SUMS."""
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise Abort(EXIT_VERIFY, f"{path.name}: entry {bad} corrupt (CRC)")
            names = archive.namelist()
            if not names or names[-1] != "manifest.json":
                raise Abort(EXIT_VERIFY, f"{path.name}: manifest.json missing at the end (export aborted?)")
            manifest = json.loads(archive.read("manifest.json"))
            sums: dict[str, str] = {}
            for line in archive.read("SHA256SUMS").decode("utf-8").splitlines():
                digest, _, name = line.partition("  ")
                sums[name] = digest
            files = manifest.get("files", [])
            for entry in files:
                hasher = hashlib.sha256()
                with archive.open(entry["path"]) as handle:
                    for block in iter(lambda: handle.read(CHUNK), b""):
                        hasher.update(block)
                if hasher.hexdigest() != entry["sha256"] or sums.get(entry["path"]) != entry["sha256"]:
                    raise Abort(EXIT_VERIFY, f"{path.name}: sha256 of {entry['path']} does not match")
            listed = {e["path"] for e in files}
            data = {n for n in names if n.startswith("captures/")}
            if listed != data:
                raise Abort(EXIT_VERIFY, f"{path.name}: manifest and content differ")
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as error:
        raise Abort(EXIT_VERIFY, f"{path.name}: unreadable ({error})") from error
    return {
        "captures": int(manifest.get("captures", 0)),
        "files": len(files),
        "skipped": manifest.get("skipped", []),
    }


def verify_log(path: Path) -> dict[str, Any]:
    """CRC of all entries; inspections and shots against export_info.json."""
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise Abort(EXIT_VERIFY, f"{path.name}: entry {bad} corrupt (CRC)")
            info = json.loads(archive.read("export_info.json"))
            with archive.open("inspections.csv") as raw:
                rows = sum(1 for _ in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline="")))
            with archive.open("shots.jsonl") as raw:
                shots = sum(1 for line in raw if line.strip())
            images = sum(1 for n in archive.namelist() if n.startswith("images/"))
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as error:
        raise Abort(EXIT_VERIFY, f"{path.name}: unreadable ({error})") from error
    if rows != int(info.get("inspections", -1)) or shots != int(info.get("shots", -1)):
        raise Abort(
            EXIT_VERIFY,
            f"{path.name}: {rows} inspections/{shots} shots, export_info.json says "
            f"{info.get('inspections')}/{info.get('shots')}",
        )
    return {
        "inspections": rows,
        "shots": shots,
        "images": images,
        "seq_first": info.get("seq_first"),
        "seq_last": info.get("seq_last"),
        "resume_seq": info.get("resume_seq"),
    }


def estimate(url: str, parts: list[str]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    if "captures" in parts:
        sizes["captures"] = int(get_json(f"{url}/captures/export/info").get("bytes", 0))
    if "log" in parts:
        disk = get_json(f"{url}/health").get("disk") or {}
        log_gb = float(disk.get("images_gb") or 0) + float(disk.get("db_gb") or 0)
        sizes["log"] = int(log_gb * 1e9)
    return sizes


def human(n: float) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


def run(args: argparse.Namespace) -> int:
    url = server_url(args.url, Path(args.config))
    if not args.target:
        raise Abort(EXIT_USAGE, "no target: pass the mounted stick or set ENAIBLE2_EXPORT_TARGET")
    target = Path(args.target)
    point = check_target(target, any_target=args.any_target)
    parts = ["captures", "log"] if args.only == "all" else [args.only]
    release = release_version(Path(__file__))
    say(f"Workstation {url}, target {target} (medium {point}), release {release}")

    health = get_json(f"{url}/health")
    say(f"Workstation: {health.get('status')}, {health.get('detail', '')}"[:200])
    sizes = estimate(url, parts)
    if "log" in sizes and args.since_seq is not None:
        say("  (log with --since-seq: the estimate is an upper bound)")
    needed = sum(sizes.values())
    free = free_bytes(target)
    say(
        f"Estimated {human(needed)} ({', '.join(f'{k} {human(v)}' for k, v in sizes.items())}), free {human(free)}"
    )
    if needed + MARGIN > free and not args.skip_space_check:
        raise Abort(EXIT_SPACE, f"not enough space on the stick: {human(needed)} needed, {human(free)} free")

    folder = next_folder(target, release)
    say(f"Folder {folder}")
    summary: dict[str, Any] = {
        "release": release,
        "server": url,
        "jetson_wall": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "since_seq": args.since_seq,
        "files": {},
    }

    def fetch(name: str, path: str, query: dict[str, Any]) -> Path:
        final = folder / name
        link = f"{url}{path}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
        say(f"Downloading {name} ...")
        shown = [0]

        def progress(n: int) -> None:
            if n // 1_000_000_000 > shown[0]:  # one line per GB
                shown[0] = n // 1_000_000_000
                say(f"  {human(n)}")

        size = download(
            link,
            final,
            max_bytes_s=args.max_mb_s * 1e6,
            retries=args.retries,
            space_left=lambda: free_bytes(folder),
            progress=progress,
        )
        say(f"  {name}: {human(size)}")
        return final

    loaded: dict[str, Path] = {}
    if "captures" in parts:
        loaded["captures.zip"] = fetch("captures.zip", "/captures/export.zip", {})
    if "log" in parts:
        query: dict[str, Any] = {"images": "true"}
        if args.since_seq is not None:
            query["since_seq"] = args.since_seq
        loaded["log.zip"] = fetch("log.zip", "/log/export.zip", query)

    say("Writing to the stick (sync) and verifying from the stick ...")
    os.sync()
    for name, final in loaded.items():
        part = final.with_name(final.name + ".part")
        drop_cache(part)
        checked = verify_captures(part) if name == "captures.zip" else verify_log(part)
        digest = sha256_file(part)
        part.replace(final)
        summary["files"][name] = {"bytes": final.stat().st_size, "sha256": digest, **checked}
    (folder / "SHA256SUMS").write_text(
        "".join(f"{v['sha256']}  {k}\n" for k, v in summary["files"].items()), encoding="utf-8"
    )
    (folder / "EXPORT.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.sync()

    say("")
    say(f"Done: {folder}")
    captures = summary["files"].get("captures.zip")
    if captures:
        skipped = f", {len(captures['skipped'])} deleted during the export" if captures["skipped"] else ""
        say(f"  Captures: {captures['captures']} ({captures['files']} files{skipped}), sha256 verified")
    log = summary["files"].get("log.zip")
    if log:
        say(
            f"  Log: {log['inspections']} inspections, {log['shots']} shots, {log['images']} images "
            f"(seq {log['seq_first']}-{log['seq_last']}); next export from here: --since-seq {log['resume_seq']}"
        )
    say("  Checksums: SHA256SUMS in the folder. The stick can be unplugged now.")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="enaible2-export",
        description="Export the station's captures and inspection log to a USB stick.",
    )
    p.add_argument(
        "target",
        nargs="?",
        default=os.environ.get("ENAIBLE2_EXPORT_TARGET") or None,
        help="mounted stick, e.g. /media/<user>/<stick> (default: $ENAIBLE2_EXPORT_TARGET)",
    )
    p.add_argument("--only", choices=("all", "captures", "log"), default="all")
    p.add_argument("--since-seq", type=int, default=None, help="log only after this inspection number")
    p.add_argument("--url", help="workstation inference URL; default: [server] url from gui.toml")
    p.add_argument("--config", default=os.environ.get("BPS_CONFIG_FILE") or str(DEFAULT_CONFIG))
    p.add_argument("--max-mb-s", type=float, default=50.0, help="throttle in MB/s (0 = none)")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--any-target", action="store_true", help="allow a target that is not a USB stick")
    p.add_argument("--skip-space-check", action="store_true", help="check space only while writing")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return run(args)
    except Abort as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        if error.code == EXIT_VERIFY:
            print("The files are left as *.part; repeat the export.", file=sys.stderr)
        return error.code
    except KeyboardInterrupt:
        print("aborted; incomplete files end in .part", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
