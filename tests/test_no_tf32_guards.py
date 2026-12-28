"""Regression tests verifying Ampere/Ada TF32 is strictly disabled during FP32 Hessian/Cholesky/refit ops."""
import pytest
import torch

from htr import encode, hout, kl_refit, lmhead, moe_encode, quantize, scale_refit, twosided, wire


def test_no_tf32_alias_and_restore(monkeypatch):
    assert twosided._no_tf32 is wire.no_tf32
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        with wire.no_tf32():
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

        # Restores cleanly even when an exception is raised inside the guarded block
        with pytest.raises(RuntimeError):
            with wire.no_tf32():
                assert torch.backends.cuda.matmul.allow_tf32 is False
                raise RuntimeError("boom")
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_gram_fp32_and_encode_group_enforce_no_tf32(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    seen = []

    orig_prep = encode.prep_H

    def spy_prep(H, W, damp=0.01):
        seen.append(("encode_group", torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
        return orig_prep(H, W, damp)

    orig_norm_psd = moe_encode._norm_psd

    def spy_norm_psd(H):
        seen.append(("softp_sq", torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
        return orig_norm_psd(H)

    monkeypatch.setattr(encode, "prep_H", spy_prep)
    monkeypatch.setattr(moe_encode, "_norm_psd", spy_norm_psd)

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # 1. encode_group (also protects quantize, encode_q38, lmhead worker, dsv41_encode)
        W = torch.randn(128, 128) * 0.02
        H = torch.eye(128)
        encode.VITERBI = None
        encode.encode_group([dict(W=W, H=H)], K=2, seed=7, shared_su=False)
        assert ("encode_group", False, False) in seen
        assert torch.backends.cuda.matmul.allow_tf32 is True

        # 2. moe_encode.softp_sq_blend_hessians
        X = torch.randn(16, 8)
        pe = torch.full((16,), 0.25)
        G = torch.randn(4, 8)
        U = torch.randn(4, 8)
        moe_encode.softp_sq_blend_hessians(X, pe, G, U, batch=8)
        assert ("softp_sq", False, False) in seen
        assert torch.backends.cuda.matmul.allow_tf32 is True

        # 3. Verify all decorated entrypoints carry the ContextDecorator wrapper
        for fn in (
            encode.encode_group,
            quantize.capture,
            lmhead.cmd_capture,
            moe_encode.gram_fp32,
            moe_encode.router_probs,
            moe_encode.soft_hessians,
            moe_encode.softp_sq_blend_hessians,
            scale_refit.refit_row_scales,
            scale_refit.refit_packed,
            hout.capture_hout_dense,
            kl_refit.refit_kl_scales_and_norms,
        ):
            assert hasattr(fn, "__wrapped__"), f"{fn.__qualname__} missing @wire.no_tf32() wrapper"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd
