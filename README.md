# NumPy 1.26.4 Windows x64 No-BLAS Wheel Recipe

Manual GitHub Actions workflow that builds an official PyPI `numpy==1.26.4` `cp312-win_amd64` wheel with `-Dallow-noblas=true -Dblas=none -Dlapack=none` (eliminating the 36.4 MiB `libopenblas64` DLL and its background thread pool while keeping full NumPy C SIMD and internal `lapack_lite` support).

Built from verified PyPI `numpy-1.26.4.tar.gz` (`sha256: 2a02aba9ed12e4ac4eb3ea9421c420301a0c6460d9830d74a9df87efa4912010`) only on manual `workflow_dispatch`.
