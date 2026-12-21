"""Shared building blocks of the enaible2 inspection pipeline.

Everything training and inference must agree on: the types that cross stage boundaries, the
crop geometry, artifact names and the bag decision. `tools/dependency_floor.py` keeps the
dependencies small.
"""

__version__ = "1.0.0"
