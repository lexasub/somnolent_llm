"""
Утилиты для SomnolentLLM.
"""

from .config import SomnolentConfig
from .device_utils import DeviceManager, get_device_manager

__all__ = ["SomnolentConfig", "DeviceManager", "get_device_manager"]
