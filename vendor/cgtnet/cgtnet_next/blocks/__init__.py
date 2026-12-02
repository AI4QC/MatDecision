"""Message-passing blocks used by the preserved CGTNet variants."""

from .conditioning import TaskAdapter, TaskFiLM, TaskRadialFiLM
from .equivariant import EquivariantSidecarBlock
from .scalar import ScalarAttentionBlock

__all__ = [
    "EquivariantSidecarBlock",
    "ScalarAttentionBlock",
    "TaskAdapter",
    "TaskFiLM",
    "TaskRadialFiLM",
]
