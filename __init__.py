"""
SomnolentLLM для Qwen3.5 (2B/4B).

Версия 3.0: Поддержка Qwen3.5 с гибридной архитектурой
- linear_attention слои (frozen)
- full_attention слои (LoRA trainable)
- Manifold-aware gradient accumulation
- CSQN оптимизатор с Natural Gradient
- Реальная консолидация во время сна
"""

__version__ = "3.0.0"
__author__ = "SomnolentLLM Team"

# Core компоненты
from .core.somnolent_llm import SomnolentLLM, GenerationOutput
from .core.sleep_engine import SleepEngine, SleepConfig, SleepPhase
from .core.fatigue_monitor import FatigueMonitor, FatigueConfig
from .core.manifold_accumulator import ManifoldAwareAccumulator, SleepPressure
from .core.csqn_optimizer import CSQNOptimizer

# Адаптеры
from .adapters.qwen35_adapter import Qwen35Adapter, Qwen35Config, LoRALinear

# Память
from .memory.episodic_buffer import (
    EpisodicBuffer,
    EpisodicBufferConfig,
    EpisodicEngram,
    EpisodicMemory,
)
from .memory.dmn_generator import DMNDreamGenerator, DreamReplayBuffer

# Утилиты
from .utils.config import SomnolentConfig, EmbryogenesisConfig
from .utils.device_utils import (
    DeviceManager,
    get_device_manager,
    get_device,
    auto_configure_dtype,
)

from .core.birth import SomnolentBirth

__all__ = [
    # Core
    "SomnolentLLM",
    "GenerationOutput",
    "SleepEngine",
    "SleepConfig",
    "SleepPhase",
    "FatigueMonitor",
    "FatigueConfig",
    "ManifoldAwareAccumulator",
    "SleepPressure",
    "CSQNOptimizer",
    "SomnolentBirth",
    "EmbryogenesisConfig",
    # Adapters
    "Qwen35Adapter",
    "Qwen35Config",
    "LoRALinear",
    # Memory
    "EpisodicBuffer",
    "EpisodicBufferConfig",
    "EpisodicEngram",
    "EpisodicMemory",
    "DMNDreamGenerator",
    "DreamReplayBuffer",
    # Utils
    "SomnolentConfig",
    "EmbryogenesisConfig",
    "DeviceManager",
    "get_device_manager",
    "get_device",
    "auto_configure_dtype",
]
