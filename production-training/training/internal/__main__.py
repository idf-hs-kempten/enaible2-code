"""Entry point of the bookkeeping stages: python -m training.internal <action> --job-dir DIR.

They run in the train interpreter because preflight and bundle need torch for weight hashes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m training.internal")
    parser.add_argument("action", choices=["preflight", "overlay", "sprites", "evaluate", "bundle", "fake"])
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--class-id", type=int, default=None)
    parser.add_argument("--stage", default=None)
    args = parser.parse_args(argv)

    from training.settings import Settings
    from training.spec import JobSpec, Layout

    settings = Settings.current()
    spec = JobSpec.load(args.job_dir)
    layout = Layout(args.job_dir, settings.corpus_dir)

    if args.action == "preflight":
        from training.internal import preflight

        return preflight.run(spec, layout, settings)
    if args.action == "overlay":
        from training.internal import overlay

        return overlay.run(spec, layout, settings)
    if args.action == "sprites":
        from training.internal import sprites

        return sprites.run(spec, layout, settings)
    if args.action == "evaluate":
        from training.internal import evaluate

        return evaluate.run(spec, layout, settings)
    if args.action == "bundle":
        from training.internal import bundle

        return bundle.run(spec, layout, settings)
    from training.internal import fake

    if not args.stage:
        parser.error("fake needs --stage")
    return fake.run(spec, layout, settings, args.stage, class_id=args.class_id)


if __name__ == "__main__":
    sys.exit(main())
