# geometry

Training and inference use the same code to turn an image and a detected instance
into a model input tensor. The checkpoint stores the backbone's normalization and
interpolation settings in `PreprocSpec`.

## Guarantees

| | |
|---|---|
| G1 | No scaling. Smaller crops are center-padded, larger ones center-cropped with `truncated=True`. `scaling="fit"` and `"global"` opt out. |
| G2 | `(image, instance, spec, seed)` fixes the output bit for bit. Random transforms draw only from the passed `torch.Generator`. |
| G3 | Fixed order: box transform, crop, mask transform, channel assembly, pad or center-crop. |
| G4 | Training and inference share geometry. Each pipeline handles its own normalization. |
| G5 | `obb` is the only exception to G1 and records its `interpolation`. |

The module rejects masks whose dimensions differ from the image. `obb` rectifies inside a square of the
box's diagonal so rotated objects are not clipped.

Morphology uses max-pooling and COCO RLE is decoded in `rle.py`, so there is no OpenCV or
pycocotools dependency.
