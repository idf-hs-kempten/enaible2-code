# sam3

Inference and training share a SAM3 detector with one text prompt per superclass.

`uv sync --extra local --extra sam3` installs what SAM3 needs. The SAM3 source is not part
of this package: `scripts/fetch_sam3.sh` clones facebookresearch/sam3 at the tested commit
into `third_party/sam3`, or set `ENAIBLE2_SAM3_SRC`. The tree is put on `sys.path` because
it declares `numpy<2`. SAM3 code and weights are licensed by Meta under the SAM License.

## API

- `Sam3Detector(checkpoint_path, bpe_path, ..., confidence_threshold=None, categories=None)`
  loads the checkpoint, refusing one with too many missing parameters. `detect(image)`
  returns `Detection`s. `DEFAULT_CATEGORIES` are `screw`, `washer` and `nut`.
- `isolated()` is a context manager around detection that restores the global TF32 flags.
- `defaults` holds `DEFAULT_CATEGORIES` and `DEFAULT_OPERATING_POINT` and needs no torch.
  The package loads the detector on first access, so the training service, which has no
  torch, reads the defaults through it.

Importing SAM3 enables TF32 for every matrix multiplication in the process on Ampere and
newer GPUs. Wrap detection in `isolated()` when training runs in the same process.
