"""Wake-on-LAN for the workstation while it does not answer.

The MAC address is taken from the ARP cache once the workstation has answered and kept
in the state directory for the next cold start.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..config import PowerSettings

log = logging.getLogger(__name__)

WOL_PORT = 9
LIMITED_BROADCAST = "255.255.255.255"
MAC_FILE = "workstation_mac.txt"
_MAC = re.compile(r"^[0-9a-f]{2}([:-]?[0-9a-f]{2}){5}$")
_INET = re.compile(r"\binet (\d+\.\d+\.\d+\.\d+/\d+)(?: brd (\d+\.\d+\.\d+\.\d+))?")


def normalise_mac(text: str) -> str | None:
    """``aa:bb:cc:dd:ee:ff`` for any common spelling, ``None`` if it is not a usable MAC."""
    raw = text.strip().lower()
    if not _MAC.match(raw):
        return None
    digits = re.sub(r"[^0-9a-f]", "", raw)
    if digits in ("000000000000", "ffffffffffff"):
        return None
    return ":".join(digits[i : i + 2] for i in range(0, 12, 2))


def magic_packet(mac: str) -> bytes:
    normal = normalise_mac(mac)
    if normal is None:
        raise ValueError(f"not a MAC address: {mac!r}")
    return b"\xff" * 6 + bytes.fromhex(normal.replace(":", "")) * 16


def server_ipv4(url: str) -> str | None:
    """IPv4 address of the server in ``[server] url``; a name is resolved once."""
    host = urlparse(url).hostname or ""
    try:
        return str(ipaddress.IPv4Address(host))
    except ValueError:
        pass
    try:
        return socket.gethostbyname(host) if host else None
    except OSError:
        return None


def arp_lookup(ip: str, arp_file: Path = Path("/proc/net/arp")) -> str | None:
    """MAC of ``ip`` from the kernel's ARP table (complete entries only)."""
    try:
        lines = arp_file.read_text().splitlines()[1:]
    except OSError:
        return None
    for line in lines:
        fields = line.split()
        # IP address, HW type, Flags, HW address, Mask, Device; flag 0x2 = complete.
        if len(fields) >= 4 and fields[0] == ip and int(fields[2], 16) & 0x2:
            return normalise_mac(fields[3])
    return None


def ip_addr_output() -> str:
    try:
        return subprocess.run(
            ("ip", "-o", "-4", "addr", "show"), capture_output=True, text=True, timeout=3
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def broadcast_targets(server_ip: str | None, ip_output: str) -> list[str]:
    """Broadcast address of the local network that contains the server, then the limited
    broadcast (which needs a route and fails on a Jetson without gateway)."""
    targets: list[str] = []
    if server_ip:
        server = ipaddress.IPv4Address(server_ip)
        for match in _INET.finditer(ip_output):
            network = ipaddress.IPv4Interface(match.group(1)).network
            if server in network and network.prefixlen < 31:
                targets.append(match.group(2) or str(network.broadcast_address))
    targets.append(LIMITED_BROADCAST)
    return list(dict.fromkeys(targets))


def udp_send(packet: bytes, targets: Sequence[str], port: int = WOL_PORT) -> list[str]:
    """Send to every target; returns the error texts (empty: all sent)."""
    errors: list[str] = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        for target in targets:
            try:
                sock.sendto(packet, (target, port))
            except OSError as exc:
                errors.append(f"{target}: {exc}")
    return errors


class WorkstationWaker:
    """Fed every monitor snapshot (monitor thread); sends while the workstation is down."""

    def __init__(
        self,
        settings: PowerSettings,
        server_url: str,
        state_dir: Path,
        *,
        clock: Callable[[], float] = time.monotonic,
        send: Callable[[bytes, Sequence[str]], list[str]] = udp_send,
        arp: Callable[[str], str | None] = arp_lookup,
        ip_output: Callable[[], str] = ip_addr_output,
    ) -> None:
        self._settings = settings
        self._server_ip = server_ipv4(server_url)
        self._mac_file = state_dir / MAC_FILE
        self._clock = clock
        self._send = send
        self._arp = arp
        self._ip_output = ip_output
        self._configured = normalise_mac(settings.mac) if settings.mac else None
        if settings.mac and self._configured is None:
            log.error("[power] mac = %r is not a MAC address; learning it instead", settings.mac)
        self._learned = self._load_learned()
        self._last_sent: float | None = None
        self._outage = False
        self._send_failed = False
        self._suppressed = False
        self.sent = 0

    @property
    def mac(self) -> str | None:
        return self._configured or self._learned

    def suppress(self) -> None:
        """After "Shut down": never wake the workstation that is just powering off."""
        self._suppressed = True

    def resume(self) -> None:
        """Shutting down the Jetson failed: wake the workstation as usual again."""
        self._suppressed = False
        self._last_sent = None

    def observe(self, snap: Any) -> None:
        if snap.connection == "online":
            if self._outage or self._learned is None:
                self._learn()
            self._outage = False
            self._send_failed = False
            self._last_sent = None
            return
        if snap.failures < 1 or self._suppressed or not self._settings.wake_on_lan:
            return
        mac = self.mac
        if mac is None:
            if not self._outage:
                log.warning("Workstation unreachable, MAC unknown: Wake-on-LAN not possible")
            self._outage = True
            return
        now = self._clock()
        # 10 % slack: with wake_interval_s equal to the poll interval, timer jitter must not
        # skip every other poll.
        if self._last_sent is not None and now - self._last_sent < 0.9 * self._settings.wake_interval_s:
            return
        targets = (
            [self._settings.broadcast]
            if self._settings.broadcast
            else broadcast_targets(self._server_ip, self._ip_output())
        )
        errors = self._send(magic_packet(mac), targets)
        if not self._outage:
            log.warning("Workstation unreachable: Wake-on-LAN to %s via %s", mac, ", ".join(targets))
        self._outage = True
        if errors and len(errors) == len(targets):
            # Nothing left the Jetson (right after boot: no address yet, "Network is
            # unreachable"). Retry with the next failed poll instead of waiting
            # wake_interval_s; log only the first of these per outage.
            if not self._send_failed:
                log.warning("Wake-on-LAN not sent, retrying with the next poll: %s", "; ".join(errors))
            self._send_failed = True
            return
        if self._send_failed:
            log.warning("Wake-on-LAN now sent via %s", ", ".join(targets))
        self._send_failed = False
        self._last_sent = now
        self.sent += 1

    def _load_learned(self) -> str | None:
        try:
            return normalise_mac(self._mac_file.read_text())
        except OSError:
            return None

    def _learn(self) -> None:
        if self._server_ip is None:
            return
        mac = self._arp(self._server_ip)
        if mac is None or mac == self._learned:
            return
        log.info("Learned workstation MAC: %s (%s)", mac, self._server_ip)
        self._learned = mac
        try:
            self._mac_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._mac_file.with_name(self._mac_file.name + ".tmp")
            with tmp.open("w") as fh:
                fh.write(mac + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            tmp.replace(self._mac_file)
        except OSError as exc:
            log.warning("Could not save workstation MAC: %s", exc)
