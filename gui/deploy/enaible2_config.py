#!/usr/bin/env python3
"""enaible2-config: show and change the station configuration on the workstation.

    enaible2-config show [section]
    enaible2-config preview pool.accept_at=0.4 pool.final_at=0.1
    enaible2-config set pool.accept_at=0.4 pool.final_at=0.1
    enaible2-config set --yes log.quota_gb=800

`preview` evaluates a changed [pool] on the active model's synthetic calibration cases
without changing anything. `set` shows before and after, asks, then sends the whole
configuration; the workstation validates it. Exit codes: 0 ok, 1 usage, 2 workstation
error, 3 refused.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from enaible2_cli import DEFAULT_CONFIG, EXIT_USAGE, Abort, say, server_url

EXIT_SERVER, EXIT_REFUSED = 2, 3
OPTIONAL = {("training", "ema_decay")}
"""Keys that may be ``none``: raw weights instead of the averaged ones. The fixed thresholds
``pool.accept_at`` and ``pool.final_at`` are left out on purpose."""


def call(method: str, url: str, body: Any = None, timeout: float = 60.0) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return answer.status, json.loads(answer.read() or b"null")
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw)
        except ValueError:
            return error.code, {"error_code": "http_error", "detail": raw[:300].decode("utf-8", "replace")}
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise Abort(EXIT_SERVER, f"{url}: workstation not reachable ({error})") from error


def expect(status: int, body: Any, what: str) -> Any:
    if status == 200:
        return body
    code = body.get("error_code", "?") if isinstance(body, dict) else "?"
    detail = body.get("detail", "") if isinstance(body, dict) else str(body)
    exit_code = EXIT_REFUSED if status in (409, 422) else EXIT_SERVER
    raise Abort(exit_code, f"{what}: HTTP {status} {code}: {detail}")


def parse_value(raw: str, current: Any, optional: bool) -> Any:
    text = raw.strip()
    if text == "" or text.lower() in ("none", "null"):
        if not optional:
            raise ValueError("must not be empty")
        return None
    if isinstance(current, bool):
        if text.lower() in ("true", "1", "yes", "on"):
            return True
        if text.lower() in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"{raw!r} is not a boolean (true/false)")
    if isinstance(current, int):
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"{raw!r} is not an integer") from None
    if isinstance(current, float) or (current is None and optional):
        try:
            return float(text.replace(",", "."))
        except ValueError:
            raise ValueError(f"{raw!r} is not a number") from None
    return text


def apply(
    config: dict[str, Any], assignments: list[str]
) -> tuple[dict[str, Any], list[tuple[str, Any, Any]]]:
    new = copy.deepcopy(config)
    changes: list[tuple[str, Any, Any]] = []
    for item in assignments:
        key, sep, raw = item.partition("=")
        section, dot, name = key.strip().partition(".")
        if not sep or not dot:
            raise Abort(EXIT_USAGE, f"{item!r}: expected section.key=value, e.g. pool.accept_at=0.4")
        block = new.get(section)
        if not isinstance(block, dict):
            known = ", ".join(k for k, v in config.items() if isinstance(v, dict))
            raise Abort(EXIT_USAGE, f"No section [{section}] (known: {known})")
        if name not in block:
            raise Abort(EXIT_USAGE, f"[{section}] has no key {name} (known: {', '.join(block)})")
        try:
            value = parse_value(raw, block[name], (section, name) in OPTIONAL)
        except ValueError as error:
            raise Abort(EXIT_USAGE, f"{key}: {error}") from error
        if block[name] != value:
            changes.append((f"{section}.{name}", block[name], value))
        block[name] = value
    return new, changes


def fmt(value: Any) -> str:
    if value is None:
        return "(not set)"
    if isinstance(value, float):
        return f"{value:.6g}"
    return json.dumps(value, ensure_ascii=False) if isinstance(value, str) else str(value)


def pct(value: Any) -> str:
    return "–" if value is None else f"{100 * float(value):.3f} %"


def show(url: str, section: str | None) -> None:
    out = expect(*call("GET", f"{url}/config"), "GET /config")
    config = out["config"]
    if section and section not in config:
        raise Abort(EXIT_USAGE, f"No section [{section}]")
    for name, block in config.items():
        if section and name != section:
            continue
        if isinstance(block, dict):
            say(f"[{name}]")
            for key, value in block.items():
                say(f"  {key} = {fmt(value)}")
        else:
            say(f"{name} = {fmt(block)}")
    say("")
    say(
        f"Thresholds of the active model: accept_at {fmt(out.get('accept_at'))}, "
        f"final_at {fmt(out.get('final_at'))} (source {out.get('policy_source')}), "
        f"synthetic final FRR {pct(out.get('synth_frr_final'))}"
    )
    if out.get("error"):
        say(
            f"WARNING: station.toml on the workstation is invalid, the last valid version applies: {out['error']}"
        )


def preview_table(url: str, before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Preview both ``[pool]`` versions; ``False`` if the new one is refused."""
    rows = []
    results = []
    for label, pool in (("before", before), ("after", after)):
        status, body = call("POST", f"{url}/config/preview", pool)
        body = expect(status, body, "POST /config/preview")
        results.append(body)
        rows.append((label, body))
    say("Preview on the synthetic calibration cases of the active model:")
    say(
        f"  {'':8} {'accept_at':>10} {'final_at':>10} {'FRR early':>11} {'FRR final':>11} {'FAR early':>11} {'FAR final':>11}"
    )
    for label, body in rows:
        if not body.get("ok"):
            say(f"  {label:8} refused: {body.get('error')}")
            continue
        say(
            f"  {label:8} {fmt(body.get('accept_at')):>10} {fmt(body.get('final_at')):>10} "
            f"{pct(body.get('synth_frr_accept')):>11} {pct(body.get('synth_frr_final')):>11} "
            f"{pct(body.get('synth_far_accept')):>11} {pct(body.get('synth_far_final')):>11}"
        )
    say("  FRR = good bags rejected, FAR = faulty bags accepted (synthetic, for comparison only).")
    return bool(results[-1].get("ok"))


def training_running(url: str) -> bool:
    status, body = call("GET", f"{url}/health", timeout=15.0)
    return status == 200 and isinstance(body, dict) and body.get("inspection_blocked") is not None


def change(url: str, assignments: list[str], *, write: bool, yes: bool) -> int:
    out = expect(*call("GET", f"{url}/config"), "GET /config")
    config = out["config"]
    new, changes = apply(config, assignments)
    if not changes:
        say("No change: the values are already set.")
        return 0
    say("Changes (before → after):")
    for key, old, value in changes:
        say(f"  {key}: {fmt(old)} → {fmt(value)}")
    pool_changed = any(key.startswith("pool.") for key, _o, _v in changes)
    if pool_changed:
        if write and training_running(url):
            raise Abort(
                EXIT_REFUSED,
                "A training run is active: [pool] can only be changed afterwards "
                "(the workstation would answer 409 training_running).",
            )
        if not preview_table(url, config["pool"], new["pool"]):
            raise Abort(EXIT_REFUSED, "the preview refuses the new [pool]; nothing changed")
    if not write:
        return 0
    if not yes:
        try:
            answer = input("Apply? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            say("Not applied.")
            return EXIT_REFUSED
    result = expect(*call("PUT", f"{url}/config", new, timeout=120.0), "PUT /config")
    say(
        f"Applied ({str(result.get('config_hash', ''))[:19]}). Thresholds: accept_at "
        f"{fmt(result.get('accept_at'))}, final_at {fmt(result.get('final_at'))} "
        f"(source {result.get('policy_source')})."
    )
    say(
        "The GUI picks up the new values within about 30 s; running inspections keep theirs. No restart needed."
    )
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="enaible2-config", description="Change the workstation's station.toml through the API."
    )
    p.add_argument("--url", help="workstation inference URL; default: [server] url from gui.toml")
    p.add_argument("--config", default=os.environ.get("BPS_CONFIG_FILE") or str(DEFAULT_CONFIG))
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("show", help="show all values and the thresholds in effect")
    s.add_argument("section", nargs="?")
    pr = sub.add_parser("preview", help="evaluate changes only, change nothing")
    pr.add_argument("assignments", nargs="+", metavar="section.key=value")
    st = sub.add_parser("set", help="apply changes (asks first)")
    st.add_argument("assignments", nargs="+", metavar="section.key=value")
    st.add_argument("--yes", action="store_true", help="do not ask")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        url = server_url(args.url, Path(args.config))
        if args.command == "show":
            show(url, args.section)
            return 0
        return change(url, args.assignments, write=args.command == "set", yes=getattr(args, "yes", False))
    except Abort as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return error.code


if __name__ == "__main__":
    sys.exit(main())
