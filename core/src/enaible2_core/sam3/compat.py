"""Runtime patches so upstream SAM3 also runs below compute capability 8.0 and outside bf16.

Patched: `perflib.fused.addmm_act`, `vitdet.Mlp` and `TransformerDecoderLayer.forward_ffn`.
`apply()` is idempotent and must run after `source.ensure_importable()`.
"""

from __future__ import annotations

from typing import Any

_applied = False


def _plain_linear_act(activation: Any, linear: Any, mat1: Any) -> Any:
    import torch
    import torch.nn.functional as F  # noqa: N812

    x = F.linear(mat1.to(linear.weight.dtype), linear.weight, linear.bias)
    if activation in (F.relu, torch.nn.ReLU):
        return torch.relu(x)
    if activation in (F.gelu, torch.nn.GELU):
        return F.gelu(x)
    raise ValueError(f"Unexpected activation {activation}")


def apply() -> None:
    global _applied
    if _applied:
        return

    import torch
    from sam3.model import decoder, vitdet
    from sam3.perflib import fused

    fused_addmm_act = fused.addmm_act

    def addmm_act(activation: Any, linear: Any, mat1: Any) -> Any:
        fast_path = (
            not torch.is_grad_enabled()
            and mat1.is_cuda
            and torch.cuda.get_device_capability(mat1.device)[0] >= 8
        )
        if fast_path:
            return fused_addmm_act(activation, linear, mat1)
        return _plain_linear_act(activation, linear, mat1)

    fused.addmm_act = addmm_act
    vitdet.addmm_act = addmm_act

    def mlp_forward(self: Any, x: Any) -> Any:
        x = addmm_act(type(self.act), self.fc1, x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x.to(self.fc2.weight.dtype))
        return self.drop2(x)

    vitdet.Mlp.forward = mlp_forward

    original_ffn = decoder.TransformerDecoderLayer.forward_ffn

    def forward_ffn(self: Any, tgt: Any) -> Any:
        return original_ffn(self, tgt.to(self.linear1.weight.dtype))

    decoder.TransformerDecoderLayer.forward_ffn = forward_ffn
    _applied = True
