from dataclasses import dataclass

import pytest

from enaible2_gui.config import PowerSettings
from enaible2_gui.core import power
from enaible2_gui.core.power import (
    LIMITED_BROADCAST,
    WorkstationWaker,
    arp_lookup,
    broadcast_targets,
    magic_packet,
    normalise_mac,
)

MAC = "02:00:00:00:00:01"
IP_OUTPUT = (
    "1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever preferred_lft forever\n"
    "2: eth0    inet 192.0.2.1/24 brd 192.0.2.255 scope global eth0\\       valid_lft forever\n"
    "3: wlan0    inet 198.51.100.20/22 scope global wlan0\\       valid_lft forever\n"
)


@dataclass
class Snap:
    connection: str = "unknown"
    failures: int = 0


def test_magic_packet_is_six_ff_and_sixteen_macs():
    packet = magic_packet("02-00-00-00-00-01")
    assert len(packet) == 102
    assert packet[:6] == b"\xff" * 6
    assert packet[6:] == bytes.fromhex("020000000001") * 16


@pytest.mark.parametrize(
    "text", ["", "00:00:00:00:00:00", "ff:ff:ff:ff:ff:ff", "02:00:00:00:00", "zz:00:00:00:00:01"]
)
def test_unusable_macs(text):
    assert normalise_mac(text) is None
    with pytest.raises(ValueError):
        magic_packet(text)


def test_arp_lookup_only_complete_entries(tmp_path):
    arp = tmp_path / "arp"
    arp.write_text(
        "IP address       HW type     Flags       HW address            Mask     Device\n"
        "192.0.2.10   0x1         0x2         02:00:00:00:00:01     *        eth0\n"
        "192.0.2.11   0x1         0x0         00:00:00:00:00:00     *        eth0\n"
    )
    assert arp_lookup("192.0.2.10", arp) == MAC
    assert arp_lookup("192.0.2.11", arp) is None
    assert arp_lookup("192.0.2.12", arp) is None
    assert arp_lookup("192.0.2.10", tmp_path / "missing") is None


def test_broadcast_of_the_network_with_the_server_first():
    assert broadcast_targets("192.0.2.10", IP_OUTPUT) == ["192.0.2.255", LIMITED_BROADCAST]
    # No "brd" given: computed from the prefix.
    assert broadcast_targets("198.51.100.159", IP_OUTPUT) == ["198.51.103.255", LIMITED_BROADCAST]
    assert broadcast_targets("172.16.0.5", IP_OUTPUT) == [LIMITED_BROADCAST]
    assert broadcast_targets(None, "") == [LIMITED_BROADCAST]


class Rig:
    def __init__(self, tmp_path, *, arp_mac=MAC, **settings):
        self.now = 0.0
        self.sent: list[tuple[bytes, list[str]]] = []
        self.arp_mac = arp_mac
        self.waker = WorkstationWaker(
            PowerSettings(**settings),
            "http://192.0.2.10:8000",
            tmp_path,
            clock=lambda: self.now,
            send=lambda packet, targets: self.sent.append((packet, list(targets))) or [],
            arp=lambda ip: self.arp_mac if ip == "192.0.2.10" else None,
            ip_output=lambda: IP_OUTPUT,
        )


def test_learns_mac_when_online_and_wakes_when_down(tmp_path):
    rig = Rig(tmp_path, wake_interval_s=60.0)
    rig.waker.observe(Snap("online"))
    assert rig.waker.mac == MAC
    assert (tmp_path / power.MAC_FILE).read_text() == MAC + "\n"
    rig.waker.observe(Snap("unknown", failures=0))
    assert rig.sent == []  # not a single failed poll yet
    rig.waker.observe(Snap("unknown", failures=1))
    assert rig.sent == [(magic_packet(MAC), ["192.0.2.255", LIMITED_BROADCAST])]
    rig.now = 30
    rig.waker.observe(Snap("offline", failures=5))
    assert len(rig.sent) == 1  # at most every wake_interval_s
    rig.now = 61
    rig.waker.observe(Snap("offline", failures=9))
    assert len(rig.sent) == 2
    rig.waker.observe(Snap("online"))
    rig.now = 62
    rig.waker.observe(Snap("offline", failures=1))  # a new outage sends at once
    assert len(rig.sent) == 3


def test_learned_mac_survives_a_restart_of_the_gui(tmp_path):
    Rig(tmp_path).waker.observe(Snap("online"))
    cold = Rig(tmp_path, arp_mac=None)  # Jetson booted, workstation still off: ARP empty
    cold.waker.observe(Snap("unknown", failures=1))
    assert cold.sent and cold.sent[0][0] == magic_packet(MAC)


def test_configured_mac_and_broadcast_win(tmp_path):
    rig = Rig(tmp_path, mac="02-00-00-00-00-02", broadcast="192.0.2.255")
    rig.waker.observe(Snap("online"))  # learns the ARP MAC, but the configured one is used
    rig.waker.observe(Snap("offline", failures=3))
    assert rig.sent == [(magic_packet("02:00:00:00:00:02"), ["192.0.2.255"])]


def test_nothing_without_mac_when_disabled_or_suppressed(tmp_path):
    unknown = Rig(tmp_path / "a", arp_mac=None)
    unknown.waker.observe(Snap("online"))
    unknown.waker.observe(Snap("offline", failures=3))
    assert unknown.sent == []

    disabled = Rig(tmp_path / "b", wake_on_lan=False)
    disabled.waker.observe(Snap("online"))
    disabled.waker.observe(Snap("offline", failures=3))
    assert disabled.sent == []

    suppressed = Rig(tmp_path / "c")
    suppressed.waker.observe(Snap("online"))
    suppressed.waker.suppress()  # "Shut down": the workstation is powering off
    suppressed.waker.observe(Snap("offline", failures=3))
    assert suppressed.sent == []


def test_udp_send_reports_errors_instead_of_raising():
    errors = power.udp_send(magic_packet(MAC), ["256.1.1.1"])
    assert len(errors) == 1 and errors[0].startswith("256.1.1.1")


def test_failed_send_is_retried_with_the_next_poll(tmp_path):
    # packet failed with "Network is unreachable" and the next one came 60 s later.
    rig = Rig(tmp_path, wake_interval_s=60.0)
    rig.waker.observe(Snap("online"))
    attempts: list[list[str]] = []
    down = True
    rig.waker._send = lambda packet, targets: (
        attempts.append(list(targets))
        or ([f"{t}: [Errno 101] Network is unreachable" for t in targets] if down else [])
    )
    rig.waker.observe(Snap("unknown", failures=1))
    rig.now = 2
    rig.waker.observe(Snap("offline", failures=2))
    assert len(attempts) == 2 and rig.waker.sent == 0
    down = False  # network up
    rig.now = 4
    rig.waker.observe(Snap("offline", failures=3))
    assert len(attempts) == 3 and rig.waker.sent == 1
    rig.now = 30
    rig.waker.observe(Snap("offline", failures=4))
    assert len(attempts) == 3  # sent: back to wake_interval_s


def test_default_sends_with_every_poll_despite_timer_jitter(tmp_path):
    rig = Rig(tmp_path)
    rig.waker.observe(Snap("online"))
    for i in range(1, 6):
        rig.now = i * 0.98  # Event.wait may return a little early
        rig.waker.observe(Snap("offline", failures=i))
    assert len(rig.sent) == 5
