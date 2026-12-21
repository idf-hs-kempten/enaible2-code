"""Stage 1: check in seconds what would otherwise fail after hours.

Writes report.json and completes sam3.json (hash, default operating point).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
from typing import Any

from enaible2_core.bundle import BundleError, Registry
from enaible2_core.bundle.io import atomic_write_text
from training import captures, gpu
from training.cleanup import free_gb
from training.commands import EXPERIMENT, EXPERIMENT_ANCHOR, STAGE_MODULES, experiment_for, optim_overrides
from training.settings import Settings
from training.spec import JobSpec, Layout, Sam3Spec

MIN_SHM_GB = 2.0
MIN_CLASSES = 2
IMAGENET_WEIGHTS = "convnext_base-6075fbad.pth"
IMAGENET_SHA256 = "6075fbad31c688f9ed013922a59daf0fc2f4dc12e6e43bc01fa840c7bd1ca2cd"


def imagenet_weights(settings: Settings) -> Path:
    torch_home = Path(os.environ.get("TORCH_HOME") or settings.cache_dir / "torch")
    return torch_home / "hub" / "checkpoints" / IMAGENET_WEIGHTS


def check_weights(path: Path) -> tuple[bool, str]:
    """A cached file must be intact; a missing one is downloaded by the training."""
    if not path.is_file():
        return True, f"{path.name} not cached, torchvision downloads it at the start of training"
    from enaible2_core.bundle.io import sha256_file

    actual = sha256_file(path).removeprefix("sha256:")
    if actual != IMAGENET_SHA256:
        return False, f"{path}: sha256 {actual[:12]}… instead of {IMAGENET_SHA256[:12]}…, delete it"
    return True, f"{path.name} cached and verified"


def _torch_cuda() -> tuple[bool, str]:
    try:
        import torch
    except ImportError:
        return False, "torch is missing in the stage environment"
    if not torch.cuda.is_available():
        return False, f"torch {torch.__version__} sees no CUDA device"
    return (
        True,
        f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.device_count()} device(s)",
    )


def _shm_gb() -> float:
    try:
        return shutil.disk_usage("/dev/shm").total / 1024**3
    except OSError:
        return 0.0


def _backgrounds(settings: Settings) -> tuple[bool, str]:
    files = settings.background_files()
    if not files:
        return False, (
            f"no background images (*.jpg, *.png) in {settings.backgrounds_dir}; photograph the empty plate"
        )
    return True, f"{len(files)} background images"


def _module_found(module: str) -> tuple[bool, str]:
    try:
        found = importlib.util.find_spec(module)
    except (ImportError, ValueError) as error:
        return False, f"{module}: {error}"
    if found is None:
        return False, f"{module} is missing in the stage environment"
    return True, str(found.origin)


def _sam3(spec: JobSpec, layout: Layout) -> tuple[bool, str]:
    if spec.sam3 is None:
        return False, "no SAM3 checkpoint configured ([sam3] checkpoint or PTRAIN_SAM3_CHECKPOINT)"
    path = Path(spec.sam3.checkpoint)
    if not path.is_file():
        return False, f"SAM3 checkpoint {path} is missing"
    sam3 = (
        Sam3Spec.model_validate_json(layout.sam3_file.read_text(encoding="utf-8"))
        if layout.sam3_file.is_file()
        else spec.sam3
    )
    completed = sam3.completed()
    if not completed.sha256:
        from enaible2_core.bundle.io import sha256_file

        completed = completed.model_copy(update={"sha256": sha256_file(path)})
    if completed != sam3 or not layout.sam3_file.is_file():
        atomic_write_text(layout.sam3_file, completed.model_dump_json(indent=2) + "\n")
    return True, f"{path.name} ({completed.sha256[:19]}…)"


def _recipe(spec: JobSpec, settings: Settings) -> tuple[bool, str]:
    """Compose the optimizer settings exactly as the training will and validate them.

    A bad combination (more warmup epochs than epochs) fails here, before the corpus update.
    """
    try:
        from enaible2_train.training.config import OptimConfig
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        from pydantic import ValidationError
    except ImportError as error:
        return False, f"train environment incomplete: {error}"
    extra = [o for o in settings.train_overrides if o.lstrip("+~").startswith("optim.")]
    overrides = [f"+experiment={experiment_for(spec)}", *optim_overrides(spec), *extra]
    try:
        with initialize_config_dir(config_dir=str(settings.stage_root / "conf"), version_base=None):
            config = compose(config_name="config", overrides=overrides)
        optim = OptimConfig.model_validate(OmegaConf.to_container(config.optim, resolve=True))
    except ValidationError as error:
        key = "anchor_epochs" if spec.anchor is not None else "epochs"
        reason = "; ".join(str(e["msg"]) for e in error.errors())
        return False, f"{reason}: [training] {key} in station.toml must exceed the recipe's warmup"
    except Exception as error:  # any composition error is a finding
        return False, f"recipe {experiment_for(spec)}: {error}"
    return True, f"{experiment_for(spec)}: {optim.epochs} epochs, warmup {optim.warmup_epochs}"


def _classes(spec: JobSpec) -> tuple[bool, str]:
    """The classifier and the bag decision need something to tell apart."""
    count = len(spec.class_order)
    if count < MIN_CLASSES:
        return False, f"{count} part class, at least {MIN_CLASSES} are required; teach another part first"
    return True, f"{count} classes"


def _eval_bags(root: Path) -> tuple[bool, str]:
    missing = [name for name in ("instances.jsonl", "units.jsonl", "images") if not (root / name).exists()]
    if missing:
        return False, f"{root}: {', '.join(missing)} missing"
    return True, f"{root} complete"


def run(spec: JobSpec, layout: Layout, settings: Settings) -> int:
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})
        print(f"[{'OK' if ok else 'FAILED'}] {name}: {detail}", flush=True)

    free = free_gb(settings.work_dir)
    record(
        "disk",
        free >= settings.min_free_disk_gb,
        f"{free:.1f} GB free under {settings.work_dir}, {settings.min_free_disk_gb:g} GB required",
    )

    if spec.fake:
        record("gpu", True, "fake mode, no GPU required")
    else:
        cards = gpu.query(settings.cuda_devices)
        if not cards:
            record(
                "gpu", False, "no GPU visible (nvidia-smi); compose: runtime nvidia, NVIDIA_VISIBLE_DEVICES"
            )
        else:
            card = cards[0]
            record("gpu", True, f"{card.name}: {card.free_gb:.1f} of {card.total_gb:.1f} GB free")
        record("classes", *_classes(spec))
        record("cuda", *_torch_cuda())
        shm = _shm_gb()
        record(
            "shm",
            shm >= MIN_SHM_GB,
            f"/dev/shm {shm:.1f} GB ({MIN_SHM_GB:g} GB required; shm_size in compose)",
        )
        if spec.anchor is None:
            record("imagenet_weights", *check_weights(imagenet_weights(settings)))
        record("sam3", *_sam3(spec, layout))
        record("backgrounds", *_backgrounds(settings))
        if spec.eval_bags:
            record("eval_bags", *_eval_bags(Path(spec.eval_bags)))
        if spec.factory_sprites:
            records = Path(spec.factory_sprites) / "records.json"
            try:
                count = len(json.loads(records.read_text(encoding="utf-8")))
                record("factory_sprites", True, f"{count} factory sprites")
            except (OSError, ValueError) as error:
                record("factory_sprites", False, f"{records}: {error}")

    registry = Registry(settings.models_dir)
    if spec.base is None:
        record("base_bundle", True, "no base bundle, training the first model")
    else:
        try:
            bundle = registry.open(spec.base.bundle_id, deep=not spec.fake)
            reteach = sorted(set(spec.new_class_ids) & set(bundle.classes.class_ids))
            record(
                "base_bundle",
                True,
                f"{bundle.bundle_id} verified" + (f"; retaught: {reteach}" if reteach else ""),
            )
        except BundleError as error:
            record("base_bundle", False, str(error))

    if spec.anchor is not None:
        try:
            anchor = registry.open(spec.anchor.bundle_id, deep=not spec.fake)
            base_arch = spec.base.arch if spec.base is not None else ""
            same = not base_arch or anchor.manifest.arch == base_arch
            record(
                "anchor",
                same,
                f"factory bundle {anchor.bundle_id} verified, {len(anchor.classes.class_ids)} classes"
                if same
                else f"factory bundle {anchor.bundle_id} is {anchor.manifest.arch}, base bundle {base_arch}",
            )
        except BundleError as error:
            record("anchor", False, str(error))

    for class_id in spec.new_class_ids:
        found = captures.load_class(layout.captures_source(settings.captures_dir), class_id)
        needed = spec.images_total if spec.mode(class_id) == "new" else 1
        problem = found.problem(needed)
        record(
            f"captures/{class_id}",
            problem is None,
            problem
            or f"{found.n_images} captures, {found.n_with_detections} with detections"
            + (f", {len(found.unreadable)} unreadable" if found.unreadable else ""),
        )

    store = settings.corpus_dir
    try:
        store.mkdir(parents=True, exist_ok=True)
        probe = store / ".preflight-probe"
        probe.write_text("ok")
        probe.unlink()
        current = store / "current"
        record(
            "corpus",
            True,
            f"{store}: current {current.readlink()}"
            if current.is_symlink()
            else f"{store}: no corpus yet, this job builds it from scratch",
        )
    except OSError as error:
        record("corpus", False, f"{store} is not writable: {error}")

    # This runs in the train interpreter, so missing modules show up here.
    if not spec.fake:
        conf = settings.stage_root / "conf" / "experiment"
        experiment = conf / f"{(EXPERIMENT_ANCHOR if spec.anchor is not None else EXPERIMENT)}.yaml"
        record("train/experiment", experiment.is_file(), str(experiment))
        if experiment.is_file():
            record("train/recipe", *_recipe(spec, settings))
        for module in STAGE_MODULES:
            record(f"train/{module}", *_module_found(module))

    ok = all(check["ok"] for check in checks)
    atomic_write_text(layout.preflight_report, json.dumps({"ok": ok, "checks": checks}, indent=2) + "\n")
    if not ok:
        failed = [f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]]
        print("preflight failed:\n  " + "\n  ".join(failed), flush=True)
    return 0 if ok else 1
