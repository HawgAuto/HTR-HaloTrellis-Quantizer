"""JIT/AOT loader for HTR-W1.1 gfx1151 HIP fractional-K & fused mixed-K MoE kernels."""
import hashlib
import importlib.util
import os
import subprocess
import sysconfig
import torch

from . import wire

_MOD = None


def _build_and_load():
    global _MOD
    if _MOD is not None:
        return _MOD
    csrc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
    hip_src = os.path.join(csrc_dir, "htr_w11_kernels.hip")
    with open(hip_src, "rb") as f:
        tag = hashlib.sha256(f.read()).hexdigest()[:10]
    build_root = os.environ.get("HTR_BUILD_DIR") or csrc_dir
    out_dir = os.path.join(build_root, f"w11_hip_gfx1151_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    so_path = os.path.join(out_dir, "htr_w11_kernels.so")

    if not os.path.exists(so_path):
        import torch.utils.cpp_extension as ce
        inc_dirs = ce.include_paths(device_type="cuda") + [sysconfig.get_path("include")]
        lib_dirs = ce.library_paths(device_type="cuda")
        cmd = [
            "hipcc", "--offload-arch=gfx1151", "-O3", "-shared", "-fPIC", "-std=c++20",
            "-DUSE_ROCM", "-D__HIP_PLATFORM_AMD__",
            "-DTORCH_EXTENSION_NAME=htr_w11_kernels",
            *[f"-I{d}" for d in inc_dirs],
            hip_src,
            *[f"-L{d}" for d in lib_dirs],
            "-ltorch", "-ltorch_cpu", "-ltorch_python", "-lc10", "-lc10_hip", "-ltorch_hip",
            "-o", so_path,
        ]
        env = dict(os.environ)
        env.setdefault("TMPDIR", "/tmp")
        subprocess.run(cmd, check=True, env=env)

    spec = importlib.util.spec_from_file_location("htr_w11_kernels", so_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MOD = mod
    return _MOD


def _use_u(generator: str) -> bool:
    if generator == "rdna24":
        return False
    if generator == "rdna24u":
        return True
    raise ValueError(f"unsupported generator={generator!r}; expected one of {wire.VALID_GENERATORS}")


def decode_raw_w11(qw, K, generator="rdna24"):
    k4 = wire.resolve_k4(K)
    return _build_and_load().decode_raw_w11(qw, k4, _use_u(generator))


def gemv_w11_m1(qw, scales, xt, K, generator="rdna24"):
    k4 = wire.resolve_k4(K)
    return _build_and_load().gemv_w11_m1(qw, scales, xt, k4, _use_u(generator))


def moe_gemv_mixed_w11(pool, meta, scales, xt, topk_ids, m, n, generator="rdna24"):
    return _build_and_load().moe_gemv_mixed_w11(pool, meta, scales, xt, topk_ids, int(m), int(n), _use_u(generator))
