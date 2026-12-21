#!/usr/bin/env python3
"""Build a local model registry with one active bundle from explicit files.

    uv run python scripts/build_dev_registry.py --root /tmp/station/models --classifier classifier.pt --evidence evidence-synth.npz --sam3 sam3.pt --classes classes.json

`--classifier` is a core classifier blob, `--evidence` the synthetic evidence set the pool
policy is fitted on, `--classes` a `ClassTable` JSON (optional). The SAM3 checkpoint is
linked into `<root>/sam3/`. The operating point is the core default unless
`--operating-point` names a JSON file `{"screw": [conf, nms], ...}`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from enaible2_core.bag.policy import EvidenceSet, PoolSettings, refit
from enaible2_core.bundle import ClassEntry, ClassTable, Registry, Sam3Ref, SuperclassPoint, build_bundle
from enaible2_core.bundle.io import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True, help="registry root (PROD_MODELS_DIR)")
    parser.add_argument("--classifier", type=Path, required=True, help="core classifier blob (.pt)")
    parser.add_argument("--evidence", type=Path, required=True, help="synthetic evidence set (.npz)")
    parser.add_argument("--sam3", type=Path, required=True, help="SAM3 checkpoint (.pt)")
    parser.add_argument("--classes", type=Path, help="ClassTable JSON with part numbers and descriptions")
    parser.add_argument("--operating-point", type=Path, help='JSON {"screw": [conf, nms], ...}')
    parser.add_argument("--label", default="development", help="label shown in the GUI")
    parser.add_argument("--copy-sam3", action="store_true", help="copy the checkpoint instead of linking")
    args = parser.parse_args()

    import torch

    from enaible2_core.artifacts import state_dict_sha256
    from enaible2_core.sam3.detector import DEFAULT_OPERATING_POINT

    blob = torch.load(args.classifier, map_location="cpu", weights_only=False)
    sha = state_dict_sha256(blob["state_dict"])
    class_ids = tuple(int(c) for c in blob["spec"]["class_ids"])
    if args.classes:
        table = ClassTable.model_validate_json(args.classes.read_text(encoding="utf-8"))
        if tuple(table.class_ids) != class_ids:
            parser.error("--classes lists other class ids (or another order) than the classifier")
    else:
        table = ClassTable(class_ids=class_ids, classes=tuple(ClassEntry(class_id=c) for c in class_ids))

    point = DEFAULT_OPERATING_POINT
    if args.operating_point:
        raw = json.loads(args.operating_point.read_text(encoding="utf-8"))
        point = {str(name): (float(v[0]), float(v[1])) for name, v in raw.items()}

    root: Path = args.root
    (root / "sam3").mkdir(parents=True, exist_ok=True)
    target = root / "sam3" / args.sam3.name
    if not target.exists():
        if args.copy_sam3:
            shutil.copy2(args.sam3, target)
        else:
            try:
                target.hardlink_to(args.sam3.resolve())
            except OSError:
                target.symlink_to(args.sam3.resolve())
    sam3 = Sam3Ref(
        checkpoint=f"sam3/{target.name}",
        sha256=sha256_file(target),
        tag=target.stem,
        operating_point={k: SuperclassPoint(conf=v[0], nms=v[1]) for k, v in point.items()},
        resolution=1008,
    )
    evidence = EvidenceSet.load(args.evidence)
    policy = refit(evidence, PoolSettings())
    with tempfile.TemporaryDirectory(dir=root) as staging:
        directory = build_bundle(
            staging,
            classifier=args.classifier,
            state_dict_sha256=sha,
            arch=str(blob["arch"]),
            class_table=table,
            sam3=sam3,
            policy=policy,
            evidence=args.evidence,
            label=args.label,
            link_classifier=True,
        )
        registry = Registry(root)
        bundle_id = registry.install(directory)
    registry.mark_factory(bundle_id)
    registry.activate(bundle_id, reason="development registry", deep=False)
    print(
        json.dumps(
            {
                "root": str(root),
                "bundle_id": bundle_id,
                "accept_at": policy.accept_at,
                "final_at": policy.final_at,
            }
        )
    )


if __name__ == "__main__":
    main()
