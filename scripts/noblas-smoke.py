"""Verify that the built NumPy 1.26.4 Windows wheel has zero BLAS DLLs and passes math smoke checks."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np


def main() -> None:
    assert np.__version__ == "1.26.4", f"Unexpected version: {np.__version__}"

    dist_dir = Path(sys.argv[1])
    wheels = list(dist_dir.glob("numpy-1.26.4-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel in {dist_dir}, found {wheels}"
    wheel = wheels[0]

    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        bad = [n for n in names if "openblas" in n.lower() or n.lower().startswith("numpy.libs/")]
        assert not bad, f"Unexpected BLAS/numpy.libs entries in wheel: {bad}"
        pyds = [n for n in names if n.lower().endswith(".pyd")]
        assert any("_multiarray_umath" in n for n in pyds), "Missing _multiarray_umath .pyd"
        print(f"Wheel: {wheel.name} ({wheel.stat().st_size:,} bytes, {len(pyds)} .pyd files, 0 BLAS DLLs)")

    cfg = np.show_config(mode="dicts")
    deps = cfg.get("Build Dependencies", {})
    print("Build Dependencies:", deps)
    blas = deps.get("blas", {})
    lapack = deps.get("lapack", {})
    assert blas.get("name") == "none" and not blas.get("found", False), f"Expected no BLAS, got {blas}"
    assert lapack.get("detection method") == "internal" or not lapack.get("found", False), (
        f"Expected internal/no LAPACK, got {lapack}"
    )

    rng = np.random.default_rng(42)
    a = rng.standard_normal((64, 32), dtype=np.float32)
    b = rng.standard_normal((32, 16), dtype=np.float32)
    c = a @ b
    assert c.shape == (64, 16) and np.all(np.isfinite(c))
    assert abs(float(np.dot(a[0], a[0])) - float(np.sum(a[0] * a[0]))) < 1e-3

    # Verify lapack_lite fallback works for linalg
    m = np.array([[3.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    u, s, vt = np.linalg.svd(m)
    assert np.allclose(u @ np.diag(s) @ vt, m, atol=1e-12)
    assert abs(float(np.linalg.norm(np.array([3.0, 4.0], dtype=np.float32))) - 5.0) < 1e-6

    # Verify rfft
    spec = np.fft.rfft(np.sin(np.linspace(0, 10, 512, dtype=np.float32)))
    assert spec.shape == (257,) and np.all(np.isfinite(spec))

    print("SIMD:", cfg.get("SIMD Extensions", {}))
    print("PASS: NumPy 1.26.4 no-BLAS smoke check passed.")


if __name__ == "__main__":
    main()
