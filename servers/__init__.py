"""
SomnolentLLM Servers Module.

Модуль содержит отдельные сервера для разных фаз жизни модели:

1. EmbryonicServer (пренатальная фаза) — кормление эмбриона (порт 8080)
   - Запускается ДО рождения модели
   - Эмбрион поглощает данные через HTTP/WebSocket
   - При насыщении → рождение (birth)

2. InferenceServer (постнатальная фаза) — инференс (порт 8000)
   - Запускается ПОСЛЕ рождения модели
   - Генерация текста, сон, память

Usage:
    # Пренатальная фаза
    python3 -m servers.embryonic_server --config server_config.yaml --port 8080
    
    # ← После насыщения → birth.py создаёт адаптер
    
    # Постнатальная фаза
    python3 -m servers.inference_server --config server_config.yaml --port 8000
"""

from .inference_server import InferenceServer, create_inference_app, InferenceServerConfig
from .embryonic_server import EmbryonicServer, create_embryonic_app, EmbryonicServerConfig

__all__ = [
    "InferenceServer",
    "EmbryonicServer",
    "create_inference_app",
    "create_embryonic_app",
    "InferenceServerConfig",
    "EmbryonicServerConfig",
]
