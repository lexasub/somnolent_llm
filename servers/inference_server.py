"""
Inference HTTP Server для SomnolentLLM.

API Endpoints:
- POST /generate — генерация текста
- POST /sleep — принудительная консолидация памяти
- POST /save — сохранение чекпоинта (адаптер + буфер)
- POST /load — загрузка чекпоинта
- GET /status — статус модели (усталость, память, GPU)
- GET /dataset/list — список сохранённых активаций
- POST /gc — принудительная очистка памяти
"""

import sys
from pathlib import Path
project_root = str(Path(__file__).parent.parent.resolve())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import os
import gc
import threading
import time
from datetime import datetime
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict

import torch
import yaml
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from utils.config import SomnolentConfig
from core.somnolent_llm import SomnolentLLM
from core.sleep_engine import SleepEngine, SleepConfig
from memory.episodic_buffer import EpisodicBuffer, EpisodicBufferConfig, EpisodicMemory


# === CONFIGURATION ===
@dataclass
class InferenceServerConfig:
    """Конфигурация inference сервера."""

    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    model_config: str = "config.qwen35.yaml"
    adapter_path: Optional[str] = None
    fatigue_enabled: bool = True
    fatigue_check_interval: float = 60.0
    fatigue_threshold: float = 0.7
    auto_sleep: bool = True
    sleep_enabled: bool = True
    min_sleep_cycles: int = 2
    nrem_steps: int = 30
    rem_steps: int = 10
    max_dataset_capacity: int = 10000
    max_gpu_memory_gb: float = 20.0

    @classmethod
    def from_yaml(cls, path: str) -> "InferenceServerConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        return cls(
            host=data.get("host", "0.0.0.0"),
            port=data.get("port", 8000),
            log_level=data.get("log_level", "info"),
            model_config=data.get("model_config", "config.qwen35.yaml"),
            adapter_path=data.get("adapter_path"),
            fatigue_enabled=data.get("fatigue", {}).get("enabled", True),
            fatigue_check_interval=data.get("fatigue", {}).get("check_interval_sec", 60),
            fatigue_threshold=data.get("fatigue", {}).get("fatigue_threshold", 0.7),
            auto_sleep=data.get("fatigue", {}).get("auto_sleep", True),
            sleep_enabled=data.get("sleep", {}).get("enabled", True),
            min_sleep_cycles=data.get("sleep", {}).get("sleep_cycles", 2),
            nrem_steps=data.get("sleep", {}).get("nrem_steps", 30),
            rem_steps=data.get("sleep", {}).get("rem_steps", 10),
            max_dataset_capacity=data.get("dataset", {}).get("max_capacity", 10000),
            max_gpu_memory_gb=data.get("memory", {}).get("max_gpu_memory_gb", 20.0),
        )


# === REQUEST/RESPONSE MODELS ===
class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Текст промпта")
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1, le=100)
    repetition_penalty: float = Field(default=1.1, ge=0.0, le=2.0)
    do_sample: bool = Field(default=True)


class GenerateResponse(BaseModel):
    text: str
    tokens_count: int
    finish_reason: str
    generation_time_sec: float
    fatigue_level: float


class DatasetListItem(BaseModel):
    memory_id: str
    source: Optional[str]
    memory_type: str
    timestamp: float
    token_count: int


class DatasetListResponse(BaseModel):
    items: List[DatasetListItem]
    total_count: int
    total_tokens: int


class SleepRequest(BaseModel):
    cycles: Optional[int] = Field(default=None, ge=1, le=10)


class SleepResponse(BaseModel):
    success: bool
    cycles_completed: int
    memories_consolidated: int
    memories_cleared: int = 0  # Очищено воспоминаний после сна
    duration_sec: float


class StatusResponse(BaseModel):
    model_loaded: bool
    model_path: Optional[str]
    device: Optional[str]
    fatigue_level: float
    is_sleeping: bool
    total_memories: int
    total_tokens: int
    gpu_memory_used_gb: float
    gpu_memory_total_gb: float
    uptime_sec: float
    adapter_loaded: bool


class SaveRequest(BaseModel):
    adapter_path: str = "output/checkpoint_adapter.pt"
    buffer_path: str = "output/checkpoint_buffer.pt"


class SaveResponse(BaseModel):
    adapter_path: str
    buffer_path: str
    memories_saved: int


class LoadRequest(BaseModel):
    adapter_path: str = "output/checkpoint_adapter.pt"
    buffer_path: str = "output/checkpoint_buffer.pt"


class LoadResponse(BaseModel):
    adapter_path: str
    buffer_path: str
    memories_loaded: int


# === SERVER CLASS ===
class InferenceServer:
    """
    Inference HTTP Server для SomnolentLLM.

    Attributes:
        config: Конфигурация сервера.
        model: SomnolentLLM модель.
        sleep_engine: Sleep Engine для консолидации.
        episodic_buffer: Эпизодический буфер памяти.
        app: FastAPI приложение.
    """

    def __init__(
        self,
        config: Optional[InferenceServerConfig] = None,
        verbose: bool = True,
    ) -> None:
        self.config = config or InferenceServerConfig()
        self.verbose = verbose

        # State
        self.model: Optional[SomnolentLLM] = None
        self.sleep_engine: Optional[SleepEngine] = None
        self.episodic_buffer: Optional[EpisodicBuffer] = None
        self.start_time: float = time.time()
        self.is_sleeping: bool = False
        self.fatigue_level: float = 0.0
        self.fatigue_monitor_thread: Optional[threading.Thread] = None
        self.stop_monitor: bool = False
        self.lock = threading.Lock()
        self.model_loaded: bool = False  # Флаг успешной загрузки модели

        # FastAPI приложение
        self.app = self._create_app()

        if verbose:
            print("=" * 60)
            print("InferenceServer инициализирован")
            print(f"  Host: {self.config.host}")
            print(f"  Port: {self.config.port}")
            print("=" * 60)

    def _create_app(self) -> FastAPI:
        """Создание FastAPI приложения с роутами."""
        app = FastAPI(
            title="SomnolentLLM Inference Server",
            description="HTTP API для SomnolentLLM с инкрементальным обучением",
            version="1.0.0",
        )

        # Регистрация роутов
        app.add_api_route("/", self._root, methods=["GET"])
        app.add_api_route("/generate", self._generate, methods=["POST"])
        app.add_api_route("/dataset/list", self._list_dataset, methods=["GET"])
        app.add_api_route("/sleep", self._sleep, methods=["POST"])
        app.add_api_route("/save", self._save, methods=["POST"])
        app.add_api_route("/load", self._load, methods=["POST"])
        app.add_api_route("/status", self._status, methods=["GET"])
        app.add_api_route("/gc", self._gc, methods=["POST"])

        # Startup/shutdown events
        @app.on_event("startup")
        async def _startup():
            await self._on_startup()

        @app.on_event("shutdown")
        async def _shutdown():
            await self._on_shutdown()

        return app

    async def _on_startup(self):
        """Инициализация при старте."""
        try:
            self._load_model()
            self.model_loaded = True
            print("\n✅ Модель загружена успешно")
        except Exception as e:
            print(f"\n❌ Ошибка загрузки модели: {e}")
            self.model_loaded = False

        # Запуск монитора усталости
        if self.config.fatigue_enabled:
            self.fatigue_monitor_thread = threading.Thread(
                target=self._fatigue_monitor, daemon=True
            )
            self.fatigue_monitor_thread.start()
            if self.verbose:
                print("🔍 Монитор усталости запущен")

    async def _on_shutdown(self):
        """Остановка при выключении."""
        self.stop_monitor = True
        if self.fatigue_monitor_thread:
            self.fatigue_monitor_thread.join(timeout=5.0)
        if self.verbose:
            print("\nСервер остановлен")

    def _load_model(self):
        """Загрузка модели и инициализация компонентов."""
        print("=" * 60)
        print("InferenceServer - Загрузка модели...")
        print("=" * 60)

        # Загрузка конфигурации
        somnolent_config = SomnolentConfig.from_yaml(self.config.model_config)

        # Создание модели
        self.model = SomnolentLLM(
            config=somnolent_config,
            verbose=self.verbose,
        )

        # Загрузка токенизатора
        print("\nЗагрузка токенизатора...")
        self.model.load_tokenizer()

        # Загрузка адаптера если указан
        if self.config.adapter_path and os.path.exists(self.config.adapter_path):
            print(f"\nЗагрузка адаптера: {self.config.adapter_path}")
            
            # Проверяем формат файла (born_model.pt или обычный адаптер)
            checkpoint = torch.load(self.config.adapter_path, map_location="cpu")
            
            if isinstance(checkpoint, dict) and "adapter_state_dict" in checkpoint:
                # Формат born_model.pt — полное состояние
                print("  📦 Обнаружен формат born_model.pt (полное состояние)")
                
                # Загрузка состояния базовой модели
                if "model_state_dict" in checkpoint:
                    self.model.model.load_state_dict(checkpoint["model_state_dict"])
                
                # Инициализация адаптера перед загрузкой (проверяем _adapter напрямую)
                if self.model._adapter is None:
                    self.model.init_adapter()
                
                # Загрузка состояния адаптера
                if "adapter_state_dict" in checkpoint:
                    self.model._adapter.load_adapter_state(checkpoint["adapter_state_dict"])
                
                print("✅ Модель и адаптер загружены")
            else:
                # Обычный формат адаптера
                print("  📦 Обычный формат адаптера")
                self.model.load_adapter(self.config.adapter_path)
                print("✅ Адаптер загружен")
        else:
            print("\nАдаптер не загружен (файл не найден)")
            self.model.init_adapter()

        # Инициализация буферов
        self.model.init_buffers()
        self.episodic_buffer = self.model.episodic_buffer

        # Проверка устройства
        print(f"\n📍 Устройство модели: {self.model.device}")
        print(f"  CUDA доступен: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

        # Автозагрузка чекпоинта
        self._autoload_checkpoint()

        # Инициализация Sleep Engine
        sleep_config = SleepConfig(
            nrem_duration=self.config.nrem_steps,
            rem_duration=self.config.rem_steps,
            min_sleep_cycles=self.config.min_sleep_cycles,
            replay_ratio=0.1,
            memory_compression=True,
            # Новые параметры для обучения во сне
            clear_buffer_after_sleep=True,
            keep_top_k_memories=100,  # Оставить 100 лучших воспоминаний
        )
        self.sleep_engine = SleepEngine(
            model=self.model.model,
            adapter=self.model.adapter,
            episodic_buffer=self.episodic_buffer,
            config=sleep_config,
            verbose=self.verbose,
        )

        print("\n✅ Модель готова к работе")
        print("=" * 60)

    def _autoload_checkpoint(self):
        """Автозагрузка чекпоинта если существует."""
        checkpoint_config = {
            "auto_load": True,
            "adapter_path": "./output/checkpoint_adapter.pt",
            "buffer_path": "./output/checkpoint_buffer.pt",
        }

        if checkpoint_config.get("auto_load", False):
            adapter_path = checkpoint_config["adapter_path"]
            buffer_path = checkpoint_config["buffer_path"]

            if os.path.exists(adapter_path) and os.path.exists(buffer_path):
                print(f"\n🔄 Автозагрузка чекпоинта...")
                self.model.load_checkpoint(adapter_path, buffer_path)
                print("✅ Чекпоинт загружен")
            else:
                print(f"\n⚠  Чекпоинт не найден (будет создан новый)")

    def _fatigue_monitor(self):
        """Фоновый монитор усталости."""
        while not self.stop_monitor:
            time.sleep(self.config.fatigue_check_interval)

            if not self.config.fatigue_enabled or self.is_sleeping:
                continue

            # Проверка усталости
            if self.fatigue_level >= self.config.fatigue_threshold:
                print(f"\n⚠️  Усталость {self.fatigue_level:.2f} >= {self.config.fatigue_threshold}")

                if self.config.auto_sleep:
                    print("🌙 Автоматический сон...")
                    with self.lock:
                        self.is_sleeping = True

                    try:
                        self._run_sleep_cycle()
                    finally:
                        with self.lock:
                            self.is_sleeping = False

    def _run_sleep_cycle(self, cycles: Optional[int] = None) -> Dict[str, Any]:
        """Запуск цикла сна."""
        start_time = time.time()

        actual_cycles = cycles or self.config.min_sleep_cycles

        # Временная модификация конфига
        original_cycles = self.sleep_engine.config.min_sleep_cycles
        self.sleep_engine.config.min_sleep_cycles = actual_cycles

        try:
            # Запуск сна
            metrics = self.sleep_engine.run_full_sleep_cycle()

            # Сброс усталости
            self.fatigue_level = 0.0

            # Сохранение обновлённого адаптера после сна
            if self.config.adapter_path and metrics.get("memories_cleared", 0) > 0:
                self.model.save_adapter(self.config.adapter_path)
                if self.verbose:
                    print(f"  💾 Адаптер сохранён: {self.config.adapter_path}")

            # Очистка памяти
            gc.collect()
            torch.cuda.empty_cache()

            return {
                "success": True,
                "cycles_completed": actual_cycles,
                "memories_consolidated": len(self.episodic_buffer.memories) if self.episodic_buffer else 0,
                "memories_cleared": metrics.get("memories_cleared", 0),
                "duration_sec": time.time() - start_time,
            }
        finally:
            self.sleep_engine.config.min_sleep_cycles = original_cycles

    def _get_gpu_memory(self) -> tuple[float, float]:
        """Получение информации о GPU памяти."""
        if not torch.cuda.is_available():
            return 0.0, 0.0

        used = torch.cuda.memory_allocated(0) / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return used, total

    # === API ENDPOINTS ===
    async def _root(self):
        """Информация о сервере."""
        return {
            "name": "SomnolentLLM Inference Server",
            "version": "1.0.0",
            "status": "running" if self.model else "loading",
        }

    async def _generate(self, request: GenerateRequest):
        """Генерация текста с автоматическим сохранением активаций."""
        if not self.model_loaded:
            raise HTTPException(status_code=503, detail="Модель загружается...")

        if self.is_sleeping:
            raise HTTPException(status_code=503, detail="Модель спит")

        start_time = time.time()

        try:
            # Генерация
            output = self.model.generate(
                prompt=request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                repetition_penalty=request.repetition_penalty,
                do_sample=request.do_sample,
            )

            # Автоматическое сохранение активаций
            # Вычисляет loss-based surprise для запоминания
            try:
                surprise = self.model.encode_and_store(
                    text=request.prompt,
                    surprise_threshold=0.3,
                )
                if surprise:
                    # Усталость растёт медленнее: 100 запросов → fatigue ~0.5
                    self.fatigue_level = min(1.0, self.fatigue_level + surprise * 0.005)
                    if self.verbose:
                        print(f"  🧠 Surprise: {surprise:.4f} → fatigue: {self.fatigue_level:.4f}")
            except Exception as e:
                if self.verbose:
                    print(f"  ⚠️  encode_and_store error: {e}")

            return GenerateResponse(
                text=output.text,
                tokens_count=len(output.tokens),
                finish_reason=output.finish_reason,
                generation_time_sec=time.time() - start_time,
                fatigue_level=self.fatigue_level,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    async def _list_dataset(self):
        """Список загруженных датасетов (активаций)."""
        if not self.episodic_buffer:
            raise HTTPException(status_code=503, detail="Буфер не инициализирован")

        items = [
            DatasetListItem(
                memory_id=f"mem_{i}",
                source=f"layer_{m.layer_idx}",
                memory_type="activation",
                timestamp=m.timestamp,
                token_count=m.inputs.numel() if hasattr(m.inputs, 'numel') else 0,
            )
            for i, m in enumerate(self.episodic_buffer.memories)
        ]

        total_tokens = sum(i.token_count for i in items)

        return DatasetListResponse(
            items=items,
            total_count=len(items),
            total_tokens=total_tokens,
        )

    async def _sleep(self, request: SleepRequest, background_tasks: BackgroundTasks):
        """Принудительная консолидация памяти."""
        if not self.sleep_engine:
            raise HTTPException(status_code=503, detail="Sleep Engine не инициализирован")

        if self.is_sleeping:
            raise HTTPException(status_code=503, detail="Модель уже спит")

        with self.lock:
            self.is_sleeping = True

        try:
            result = self._run_sleep_cycle(cycles=request.cycles)
            return SleepResponse(**result)
        finally:
            with self.lock:
                self.is_sleeping = False

    async def _save(self, request: SaveRequest):
        """Сохранение чекпоинта (адаптер + буфер)."""
        if not self.model:
            raise HTTPException(status_code=503, detail="Модель не загружена")

        with self.lock:
            info = self.model.save_checkpoint(
                adapter_path=request.adapter_path,
                buffer_path=request.buffer_path,
            )

        return SaveResponse(**info)

    async def _load(self, request: LoadRequest):
        """Загрузка чекпоинта (адаптер + буфер)."""
        if not self.model:
            raise HTTPException(status_code=503, detail="Модель не загружена")

        with self.lock:
            info = self.model.load_checkpoint(
                adapter_path=request.adapter_path,
                buffer_path=request.buffer_path,
            )

        return LoadResponse(**info)

    async def _status(self):
        """Статус модели."""
        gpu_used, gpu_total = self._get_gpu_memory()

        return StatusResponse(
            model_loaded=self.model_loaded,
            model_path=self.model.config.model_path if self.model else None,
            device=str(self.model.device) if self.model else None,
            fatigue_level=self.fatigue_level,
            is_sleeping=self.is_sleeping,
            total_memories=len(self.episodic_buffer.memories) if self.episodic_buffer else 0,
            total_tokens=sum(m.inputs.numel() for m in self.episodic_buffer.memories) if self.episodic_buffer else 0,
            gpu_memory_used_gb=gpu_used,
            gpu_memory_total_gb=gpu_total,
            uptime_sec=time.time() - self.start_time,
            adapter_loaded=self.model is not None and self.model._adapter is not None,
        )

    async def _gc(self):
        """Принудительная очистка памяти."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gpu_used, gpu_total = self._get_gpu_memory()

        return {
            "success": True,
            "gpu_memory_used_gb": gpu_used,
            "gpu_memory_freed": "N/A",
        }

    def run(self) -> None:
        """Запуск сервера (блокирующий)."""
        import uvicorn

        if self.verbose:
            print(f"\n🚀 Запуск InferenceServer на {self.config.host}:{self.config.port}")

        uvicorn.run(
            self.app,
            host=self.config.host,
            port=self.config.port,
            log_level=self.config.log_level,
        )

    async def start_async(self) -> None:
        """Асинхронный запуск сервера."""
        import uvicorn

        config = uvicorn.Config(
            self.app,
            host=self.config.host,
            port=self.config.port,
            log_level=self.config.log_level,
        )
        server = uvicorn.Server(config)
        await server.serve()


# === HELPER FUNCTIONS ===
def create_inference_app(
    config: Optional[InferenceServerConfig] = None,
    verbose: bool = True,
) -> FastAPI:
    """
    Создание и настройка InferenceServer.

    Args:
        config: Конфигурация.
        verbose: Выводить ли отладочную информацию.

    Returns:
        FastAPI: Настроенное приложение.
    """
    server = InferenceServer(config=config, verbose=verbose)
    return server.app


# === MAIN ===
def main():
    """Запуск сервера."""
    import argparse

    parser = argparse.ArgumentParser(description="SomnolentLLM Inference HTTP Server")
    parser.add_argument("--config", type=str, default="server_config.yaml", help="Путь к конфигу")
    parser.add_argument("--host", type=str, default=None, help="Host для сервера")
    parser.add_argument("--port", type=int, default=None, help="Port для сервера")
    args = parser.parse_args()

    # Загрузка конфигурации
    config_path = args.config
    if os.path.exists(config_path):
        config = InferenceServerConfig.from_yaml(config_path)
    else:
        config = InferenceServerConfig()

    # Переопределение из аргументов
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port

    # Создание и запуск сервера
    server = InferenceServer(config=config, verbose=True)
    server.run()


if __name__ == "__main__":
    main()
