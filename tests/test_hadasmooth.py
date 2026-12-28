"""Unit & integration tests for codec-agnostic HadaSmooth (arXiv:2612.31016) with HTR-W1.1 & kl_refit."""
import copy
import pytest
import torch
import torch.nn as nn

from htr import encode, hadasmooth, kl_refit, wire


@pytest.mark.parametrize("dim", [128, 768, 1280, 1536, 2048, 2304, 3072, 4096, 5120])
def test_hadamard_orthonormality_and_factorized_parity(dim):
    rot = hadasmooth.HadamardRotator(dim, dtype=torch.float64)
    # Test small/medium dims against explicit dense matrix; test all dims via round-trip H^T (H x) == x
    g = torch.Generator().manual_seed(42 + dim)
    x = torch.randn(4, dim, generator=g, dtype=torch.float64)
    y = rot.rotate_act(x)
    # Since H is orthogonal, rotate_weight(rotate_act(x)) = (x H^T) H = x!
    x_rec = rot.rotate_weight(y, fp64=True)
    assert (x - x_rec).abs().max().item() < 1e-11
    # Norm preservation ||H x|| == ||x||
    assert (y.norm(dim=-1) - x.norm(dim=-1)).abs().max().item() < 1e-11

    if dim <= 1536:
        H = rot.to_dense(dtype=torch.float64)
        eye = torch.eye(dim, dtype=torch.float64)
        assert (H.T @ H - eye).abs().max().item() < 1e-11
        assert (H @ H.T - eye).abs().max().item() < 1e-11
        # Exact identity: rotate_act(x) == x @ H^T, rotate_weight(W) == W @ H
        assert (y - (x @ H.T)).abs().max().item() < 1e-11
        W = torch.randn(17, dim, generator=g, dtype=torch.float64)
        assert (rot.rotate_weight(W, fp64=True) - (W @ H)).abs().max().item() < 1e-11
        # Exact forward logit parity: (x H^T) W^T == x (W H)^T even for skew-symmetric Paley-I!
        l_wrap = y @ W.T
        l_fold = x @ (W @ H).T
        assert (l_wrap - l_fold).abs().max().item() < 1e-10


class _TinyLM(nn.Module):
    def __init__(self, vocab=96, dim=768, tied=False):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        if tied:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(self, ids):
        x = self.embed_tokens(ids)
        x = self.norm(x + torch.tanh(self.fc1(x)))
        return self.lm_head(x)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("dim", [128, 768])
def test_apply_and_fold_exact_parity_tied_and_untied(tied, dim):
    torch.manual_seed(123)
    m = _TinyLM(vocab=64, dim=dim, tied=tied)
    ids = torch.randint(0, 64, (2, 8))

    hadasmooth.apply_hadasmooth(m, freeze_final_norm=True)
    assert isinstance(m.lm_head, hadasmooth.HadaSmoothLinear)
    assert m.norm.weight.requires_grad is False
    if tied:
        assert isinstance(m.embed_tokens, hadasmooth.DualHadamardEmbedding)
    else:
        assert isinstance(m.embed_tokens, nn.Embedding)

    # Run 1 gradient step so wrapped weights move in rotated basis
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    loss = m(ids).pow(2).mean()
    loss.backward()
    opt.step()

    with torch.no_grad():
        logits_wrapped = m(ids).clone()
    hadasmooth.fold_hadamard_weights(m)

    assert isinstance(m.lm_head, nn.Linear)
    assert isinstance(m.embed_tokens, nn.Embedding)
    if tied:
        assert m.embed_tokens.weight is m.lm_head.weight
    with torch.no_grad():
        logits_folded = m(ids)
    torch.testing.assert_close(logits_wrapped, logits_folded, rtol=1e-5, atol=1e-4)


def test_compute_mvf_diagnostic():
    # Constant residual vector -> MVF == 1.0
    c = torch.ones(64, 128)
    assert abs(hadasmooth.compute_mvf(c) - 1.0) < 1e-6
    # Zero-mean isotropic -> MVF ~ 0.0
    torch.manual_seed(0)
    z = torch.randn(4096, 128)
    z = z - z.mean(dim=0, keepdim=True)
    assert hadasmooth.compute_mvf(z) < 1e-6


def test_hadasmooth_folded_weights_roundtrip_htr_w11_and_kl_refit():
    torch.manual_seed(7)
    teacher = _TinyLM(vocab=128, dim=128, tied=False).eval()
    student = copy.deepcopy(teacher).eval()

    # Encode fc1 in HTR-W1.1 rdna24u K=3
    encode.VITERBI = None
    W = student.fc1.weight.detach().float()
    H = torch.eye(128)
    rec = encode.encode_group([dict(W=W, H=H)], K=3, seed=42, shared_su=False, generator="rdna24u")[0]
    packed_map = {"fc1": {k: rec[k] for k in ("qweight", "scales", "su", "sv")}}
    qw_before = packed_map["fc1"]["qweight"].clone()

    calib_ids = torch.randint(0, 128, (8, 12))
    res = kl_refit.refit_kl_scales_and_norms(
        teacher,
        student,
        packed_map,
        calib_ids,
        steps=6,
        batch_size=4,
        lr=5e-3,
        hadasmooth_lm_head=True,
        freeze_final_norm=True,
        device="cpu",
    )
    assert isinstance(student.lm_head, nn.Linear)
    assert "lm_head.weight" in res["updated_extra"]
    assert torch.equal(res["updated_packed"]["fc1"]["qweight"], qw_before)
    assert res["final_kl"] <= res["initial_kl"] + 1e-5
    # Verify folded lm_head also cleanly encodes in HTR-W1.1 rdna24u!
    rec_head = encode.encode_group(
        [dict(W=student.lm_head.weight.detach().float(), H=torch.eye(128))],
        K=3, seed=99, shared_su=False, generator="rdna24u",
    )[0]
    W_hat = wire.dequant(rec_head["qweight"], rec_head["scales"], rec_head["su"], rec_head["sv"], generator="rdna24u")
    assert W_hat.shape == (128, 128)


def test_apply_hadasmooth_pre_rotate_step0_exact():
    from htr.hadasmooth import apply_hadasmooth, fold_hadamard_weights
    torch.manual_seed(7)
    for tied in (False, True):
        m = _TinyLM(vocab=64, dim=128, tied=tied)
        x = torch.randint(0, 64, (2, 10))
        with torch.no_grad():
            ref = m(x).clone()
        apply_hadasmooth(m, freeze_final_norm=True, block_size=128, pre_rotate=True)
        with torch.no_grad():
            step0 = m(x).clone()
        torch.testing.assert_close(step0, ref, rtol=1e-5, atol=1e-4)
        fold_hadamard_weights(m)
        with torch.no_grad():
            folded = m(x).clone()
        torch.testing.assert_close(folded, ref, rtol=1e-5, atol=1e-4)
