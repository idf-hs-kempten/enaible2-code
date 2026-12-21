#!/usr/bin/env python3
"""Full class posteriors for logged inspections, from the stored images and boxes.

The log keeps only the top 3 classes per detection, which is enough for `replay_log.py` but
not for experiments per crop. This reruns the bundle's classifier on the logged boxes (no
SAM3). Shots without an image keep their top 3 with the rest spread evenly (`approx`).

    python scripts/reclassify_log.py inspections.db --bundle bundles/<id> --out probs.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enaible2_core.calibration import softmax
from inference.classifier import load_classifier


def approx_row(top: list[list[float]], class_ids: tuple[int, ...]) -> np.ndarray:
    """A full posterior from a logged top 3, the rest spread evenly over the other columns."""
    row = np.zeros(len(class_ids), dtype=np.float64)
    column = {c: j for j, c in enumerate(class_ids)}
    for class_id, p in top:
        row[column[int(class_id)]] = float(p)
    rest = max(0.0, 1.0 - row.sum())
    free = row == 0.0
    row[free] = rest / max(1, int(free.sum()))
    return row / row.sum()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("db", type=Path)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--images", type=Path, help="root of image_path (default: next to db)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    images = args.images or args.db.parent
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    policy = json.loads((args.bundle / "pool_policy.json").read_text(encoding="utf-8"))
    temperature = float(policy["temperature"])
    classifier = load_classifier(
        args.bundle / "classifier.pt",
        device=args.device,
        load_prototypes=False,
        expected_sha256=manifest["state_dict_sha256"],
    )
    class_ids = tuple(int(c) for c in classifier.class_ids)

    con = sqlite3.connect(args.db)
    inspections = con.execute(
        "select id, seq, bag_id, bom, bundle_id, decision, reason, shots_used, confidence "
        "from inspections order by seq"
    ).fetchall()
    out: list[dict[str, Any]] = []
    worst_top1 = 0.0
    swapped = 0
    checked = 0
    for iid, seq, bag, bom, bundle_id, decision, reason, used, confidence in inspections:
        if bundle_id != manifest["bundle_id"]:
            raise SystemExit(f"{iid}: logged under {bundle_id}, not {manifest['bundle_id']}")
        shots = []
        for index, kind, failed, detections, image_path in con.execute(
            "select shot_index, kind, failed, detections, image_path from shots "
            "where inspection_id = ? order by shot_index",
            (iid,),
        ):
            dets = json.loads(detections)
            if image_path:
                array = np.asarray(Image.open(images / image_path).convert("RGB"))
                logits = classifier.classify(array, [d["box_xywh"] for d in dets]).logits
                probs = softmax(logits, temperature) if len(dets) else np.zeros((0, len(class_ids)))
                for d, row in zip(dets, probs, strict=True):
                    logged = d["top"][0]
                    j = class_ids.index(int(logged[0]))
                    worst_top1 = max(worst_top1, abs(float(row[j]) - float(logged[1])))
                    swapped += int(class_ids[int(row.argmax())] != int(logged[0]))
                    checked += 1
                approx = False
            else:
                logits = None
                probs = np.array([approx_row(d["top"], class_ids) for d in dets]).reshape(
                    len(dets), len(class_ids)
                )
                approx = True
            shots.append(
                {
                    "index": int(index),
                    "kind": kind,
                    "failed": bool(failed),
                    "probs": probs,
                    "logits": logits,
                    "approx": approx,
                }
            )
        out.append(
            {
                "inspection_id": iid,
                "seq": seq,
                "bag_id": bag,
                "bom": json.loads(bom),
                "decision": decision,
                "reason": reason,
                "shots_used": used,
                "confidence": confidence,
                "shots": shots,
            }
        )
        print(f"{seq} {bag} {decision}: {len(shots)} images", flush=True)

    payload = {
        "bundle_id": manifest["bundle_id"],
        "temperature": temperature,
        "class_ids": class_ids,
        "inspections": out,
        "check": {"rows": checked, "argmax_swapped": swapped, "max_abs_top1_diff": worst_top1},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as handle:
        pickle.dump(payload, handle)
    print(f"checked: {checked} rows, argmax changed {swapped}, max |Δ top1| {worst_top1:.4f} → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
