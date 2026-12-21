"""production-training: teaching new part classes at the station as a resumable job.

Captures → sprites → corpus update (scenes + SAM3) → training from ImageNet → synthetic
logits → pool fit → checks (warnings only) → candidate bundle in the shared registry.
Activation happens elsewhere, by the operator through inference.
"""
