"""Minimal kaolin stand-in (VoxHammer adaptation, ours).

TRELLIS uses kaolin only for `from kaolin.utils.testing import check_tensor` (flexicubes.py). The
NVIDIA kaolin wheels for torch 2.4/cu121 (0.16.0, 0.17.0, 0.18.0) link kaolin/_C.so against
GLIBC_2.29 and Leonardo's RHEL8 has glibc 2.28, so `import kaolin` fails there. This package
provides that one function, copied verbatim from kaolin 0.17.0 (Apache-2.0, NVIDIA). Anything else
from kaolin raises ImportError on purpose.
"""
__version__ = "0.0.1+voxhammer-shim"
IS_SHIM = True
