"""
Модули памяти для SomnolentLLM.
"""

from .episodic_buffer import EpisodicBuffer, EpisodicBufferConfig, EpisodicEngram, EpisodicMemory
from .dmn_generator import DMNDreamGenerator, DreamReplayBuffer

__all__ = [
    "EpisodicBuffer",
    "EpisodicBufferConfig",
    "EpisodicEngram",
    "EpisodicMemory",
    "DMNDreamGenerator",
    "DreamReplayBuffer",
]
