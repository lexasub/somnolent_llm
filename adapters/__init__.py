"""
Адаптеры для гибридной архитектуры Qwen3.5.
"""

from .base_adapter import BaseAdapter
from .qwen35_adapter import Qwen35Adapter

__all__ = ["BaseAdapter", "Qwen35Adapter"]
