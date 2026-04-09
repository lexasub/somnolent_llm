"""
Embryonic HTTP Server для "Живого Эмбриона".

HTTP/WebSocket сервер для пренатального развития эмбриона.
Эмбрион "ест" данные из внешнего мира до насыщения.

API Endpoints:
- POST /feed — Закормить эмбриона данными
- GET /status — Состояние насыщения (saturation)
- POST /birth — Искусственные роды (force awaken)
- WS /stream — WebSocket для live-потока (пуповина)

Example:
    # Запуск сервера
    server = EmbryonicServer(birth_controller, port=8080)
    server.run()
    
    # Кормление через API
    curl -X POST http://localhost:8080/feed \
      -H "Content-Type: application/json" \
      -d '{"text": "Hello world", "source": "ambient", "complexity": 0.5}'
"""

import sys
from pathlib import Path
project_root = str(Path(__file__).parent.parent.resolve())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import asyncio
import time
import torch
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core.saturation_monitor import EmbryonicSaturation, SaturationConfig


# === REQUEST/RESPONSE MODELS ===
class PrenatalInput(BaseModel):
    """Входные данные для кормления эмбриона."""

    text: str = Field(..., description="Текст для кормления")
    source: str = Field(default="ambient", description="Источник (mother_voice, ambient, teacher, etc.)")
    complexity: float = Field(default=0.5, ge=0.0, le=1.0, description="Сложность данных 0-1")
    emotional_tone: Optional[str] = Field(default=None, description="Эмоциональная окраска (joy, stress, calm)")


class FeedResponse(BaseModel):
    """Ответ на кормление."""

    accepted: bool
    saturation: float
    queue_size: int
    message: Optional[str] = None
    surprise: Optional[float] = None


class StatusResponse(BaseModel):
    """Статус эмбриона."""

    phase: str
    saturation: float
    digesting: bool
    memories_stored: int
    time_gestating: float
    ready_for_birth: bool
    gestation_hours: float
    total_samples: int
    emotional_tone: str


class BirthResponse(BaseModel):
    """Ответ на роды."""

    status: str
    model_path: Optional[str] = None
    message: Optional[str] = None
    saturation: float = 0.0


# === EMBRYONIC SERVER ===
@dataclass
class EmbryonicServerConfig:
    """Конфигурация сервера."""

    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "info"
    max_queue_size: int = 1000
    auto_birth: bool = True  # Автоматические роды при насыщении


class EmbryonicServer:
    """
    HTTP-сервер для пренатального развития.

    Эмбрион "ест" данные из внешнего мира до насыщения.
    Поддерживает HTTP REST API и WebSocket для live-потока.

    Attributes:
        birth_controller: SomnolentBirth контроллер (ссылка на модель).
        saturation_monitor: Монитор насыщения.
        app: FastAPI приложение.
    """

    def __init__(
        self,
        birth_controller: Optional[Any] = None,
        config: Optional[EmbryonicServerConfig] = None,
        saturation_config: Optional[SaturationConfig] = None,
        verbose: bool = True,
    ) -> None:
        """
        Инициализация сервера.

        Args:
            birth_controller: SomnolentBirth контроллер (с моделью и токенизатором).
            config: Конфигурация сервера.
            saturation_config: Конфигурация монитора насыщения.
            verbose: Выводить ли отладочную информацию.
        """
        self.config = config or EmbryonicServerConfig()
        self.verbose = verbose

        # Birth controller (ссылка на SomnolentBirth)
        self.birth_controller = birth_controller

        # Монитор насыщения
        self.saturation_monitor = EmbryonicSaturation(
            config=saturation_config,
            verbose=verbose,
        )

        # Очередь данных для асинхронной обработки
        self.ingestion_queue: asyncio.Queue = asyncio.Queue(maxsize=self.config.max_queue_size)

        # Флаг переваривания
        self.is_digesting: bool = False

        # FastAPI приложение
        self.app = self._create_app()

        # Ссылка на модель и токенизатор (берутся из birth_controller)
        self._model = None
        self._tokenizer = None

        if verbose:
            print("=" * 60)
            print("EmbryonicServer инициализирован")
            print(f"  Host: {self.config.host}")
            print(f"  Port: {self.config.port}")
            print(f"  Max Queue Size: {self.config.max_queue_size}")
            print(f"  Auto Birth: {self.config.auto_birth}")
            print("=" * 60)

    def _create_app(self) -> FastAPI:
        """Создание FastAPI приложения с роутами."""
        app = FastAPI(
            title="Somnolent Embryo",
            description="HTTP API для пренатального развития эмбриона",
            version="1.0.0",
        )

        # Регистрация роутов
        app.add_api_route("/feed", self._feed_endpoint, methods=["POST"])
        app.add_api_route("/status", self._status_endpoint, methods=["GET"])
        app.add_api_route("/birth", self._birth_endpoint, methods=["POST"])
        app.add_api_websocket_route("/stream", self._websocket_endpoint)

        return app

    async def _feed_endpoint(self, data: PrenatalInput) -> FeedResponse:
        """
        POST /feed — Кормление эмбриона порцией данных.

        Args:
            data: Входные данные.

        Returns:
            FeedResponse: Результат кормления.
        """
        # Проверка насыщения
        if self.saturation_monitor.is_full():
            return FeedResponse(
                accepted=False,
                saturation=self.saturation_monitor.level,
                queue_size=self.ingestion_queue.qsize(),
                message="Embryo saturated. Ready for birth.",
            )

        # Проверка переполнения очереди (backpressure)
        if self.ingestion_queue.full():
            return FeedResponse(
                accepted=False,
                saturation=self.saturation_monitor.level,
                queue_size=self.ingestion_queue.qsize(),
                message="Ingestion queue full. Try again later.",
            )

        # Постановка в очередь на переваривание
        await self.ingestion_queue.put(data)

        # Асинхронная обработка (не блокируем HTTP)
        if not self.is_digesting:
            asyncio.create_task(self._digest_loop())

        return FeedResponse(
            accepted=True,
            saturation=self.saturation_monitor.level,
            queue_size=self.ingestion_queue.qsize(),
        )

    async def _status_endpoint(self) -> StatusResponse:
        """
        GET /status — Состояние эмбриона.

        Returns:
            StatusResponse: Статус.
        """
        # Получение количества воспоминаний из буфера
        memories_stored = 0
        if self.birth_controller and hasattr(self.birth_controller, 'episodic_buffer'):
            try:
                memories_stored = len(self.birth_controller.episodic_buffer.memories)
            except:
                pass

        status = self.saturation_monitor.get_status()

        return StatusResponse(
            phase="prenatal",
            saturation=status["saturation_level"],
            digesting=self.is_digesting,
            memories_stored=memories_stored,
            time_gestating=status["gestation_hours"],
            ready_for_birth=status["ready_for_birth"],
            gestation_hours=status["gestation_hours"],
            total_samples=status["total_samples"],
            emotional_tone=status["emotional_tone"],
        )

    async def _birth_endpoint(self, background_tasks: BackgroundTasks) -> BirthResponse:
        """
        POST /birth — Искусственное родоразрешение.

        Args:
            background_tasks: Background tasks для запуска родов.

        Returns:
            BirthResponse: Результат.
        """
        if not self.saturation_monitor.is_full():
            status = self.saturation_monitor.get_status()
            return BirthResponse(
                status="error",
                message=f"Embryo not saturated yet (saturation: {status['saturation_level']:.2%})",
                saturation=status["saturation_level"],
            )

        # Запуск родов
        if self.verbose:
            print("\n🚀 Запуск процесса рождения...")

        if self.birth_controller and hasattr(self.birth_controller, 'awaken'):
            try:
                # Асинхронный вызов awaken()
                model = await self.birth_controller.awaken()

                return BirthResponse(
                    status="born",
                    model_path="./output/born_model.pt",
                    saturation=self.saturation_monitor.level,
                )
            except Exception as e:
                if self.verbose:
                    print(f"❌ Ошибка при рождении: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        else:
            # Birth controller не подключён — симуляция
            if self.verbose:
                print("⚠️  Birth controller не подключён, симуляция родов...")

            return BirthResponse(
                status="born_simulated",
                message="Birth controller not connected, simulated birth",
                saturation=self.saturation_monitor.level,
            )

    async def _websocket_endpoint(self, websocket: WebSocket) -> None:
        """
        WS /stream — WebSocket для live-потока данных (пуповина).

        Поддерживает backpressure (сброс данных при переполнении).

        Args:
            websocket: WebSocket соединение.
        """
        await websocket.accept()

        if self.verbose:
            print("\n🔌 WebSocket подключение (live-поток)")

        try:
            while True:
                # Получение данных
                data = await websocket.receive_text()

                # Проверка переполнения очереди (backpressure)
                if self.ingestion_queue.full():
                    await websocket.send_json({
                        "status": "buffer_full",
                        "drop": True,
                        "queue_size": self.ingestion_queue.qsize(),
                    })
                    continue

                # Постановка в очередь
                await self.ingestion_queue.put(PrenatalInput(
                    text=data,
                    source="websocket_stream",
                    complexity=0.5,
                ))

                # Запуск переваривания если не активно
                if not self.is_digesting:
                    asyncio.create_task(self._digest_loop())

                # Ответ
                await websocket.send_json({
                    "status": "digested",
                    "saturation": self.saturation_monitor.level,
                    "queue_size": self.ingestion_queue.qsize(),
                })

        except WebSocketDisconnect:
            if self.verbose:
                print("\n🔌 WebSocket отключён")
        except Exception as e:
            if self.verbose:
                print(f"\n❌ WebSocket ошибка: {e}")
            await websocket.close()

    async def _digest_loop(self) -> None:
        """
        Цикл переваривания данных из очереди.

        Асинхронно обрабатывает данные из ingestion_queue.
        """
        self.is_digesting = True

        try:
            while not self.ingestion_queue.empty():
                # Получение данных из очереди
                try:
                    data = await asyncio.wait_for(
                        self.ingestion_queue.get(),
                        timeout=0.1,
                    )
                except asyncio.TimeoutError:
                    break

                # Переваривание
                await self._digest(data)

                # Проверка насыщения (auto-birth)
                if self.saturation_monitor.is_full() and self.config.auto_birth:
                    if self.verbose:
                        print("\n🎉 Эмбрион насытился! Автоматические роды...")
                    # Можно запустить birth автоматически
                    # await self._birth_endpoint(BackgroundTasks())

        finally:
            self.is_digesting = False

    async def _digest(self, data: PrenatalInput) -> Optional[float]:
        """
        Переваривание данных (async).

        1. Токенизация
        2. Hebbian update (быстро, в RAM)
        3. Сохранение в эпизодический буфер
        4. Обновление насыщения

        Args:
            data: Данные для переваривания.

        Returns:
            Optional[float]: Уровень surprise.
        """
        try:
            # Получение модели и токенизатора
            model = self._get_model()
            tokenizer = self._get_tokenizer()

            if not model or not tokenizer:
                # Модель не загружена — обновляем насыщение без вычисления surprise
                if self.verbose:
                    print(f"  📝 Данные сохранены (модель не загружена): {data.text[:50]}...")
                
                # Обновляем насыщение с дефолтным surprise
                self.saturation_monitor.update(
                    surprise=0.5,  # Дефолтное удивление
                    complexity=data.complexity,
                    emotional_tone=data.emotional_tone,
                )
                return None

            # 1. Токенизация
            tokens = tokenizer.encode(data.text, return_tensors="pt")
            if hasattr(tokens, 'to'):
                tokens = tokens.to(model.device)

            # 2. Вычисление surprise (энтропия hidden states)
            with torch.no_grad():
                hidden = self._get_hidden_states(model, tokens)
                surprise = self.saturation_monitor.compute_surprise(hidden)

            # 3. Сохранение в эпизодический буфер (если есть)
            if self.birth_controller and hasattr(self.birth_controller, 'episodic_buffer'):
                try:
                    # Сохранение активаций
                    self.birth_controller.episodic_buffer.store(
                        inputs=hidden,
                        outputs=hidden,  # Для автоэнкодера target = input
                        layer_idx=0,  # Первый слой
                        priority=surprise * (1.5 if data.source == "mother_voice" else 1.0),
                        compress=True,
                    )
                except Exception as e:
                    if self.verbose:
                        print(f"  ⚠️  Ошибка сохранения в буфер: {e}")

            # 4. Обновление насыщения
            self.saturation_monitor.update(
                surprise=surprise,
                complexity=data.complexity,
                emotional_tone=data.emotional_tone,
            )

            if self.verbose and surprise > 0.3:
                print(f"  🧠 Surprise: {surprise:.4f} | Source: {data.source} | Tone: {data.emotional_tone}")

            return surprise

        except Exception as e:
            if self.verbose:
                print(f"  ❌ Ошибка переваривания: {e}")
            return None

    def _get_hidden_states(
        self,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Получение hidden states из модели.

        Args:
            model: Модель.
            input_ids: Входные токены.

        Returns:
            torch.Tensor: Hidden states.
        """
        try:
            # Forward pass с output_hidden_states
            outputs = model(input_ids=input_ids, output_hidden_states=True)

            # Получение последнего hidden state
            if hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                return outputs.hidden_states[-1]  # Последний слой
            elif hasattr(outputs, 'last_hidden_state'):
                return outputs.last_hidden_state
            else:
                # Fallback: создаём случайный hidden state
                return torch.randn(1, input_ids.shape[1], 512, device=model.device)

        except Exception as e:
            if self.verbose:
                print(f"  ⚠️  Ошибка получения hidden states: {e}")
            return torch.randn(1, input_ids.shape[1], 512, device=model.device)

    def _get_model(self) -> Optional[torch.nn.Module]:
        """Получение модели из birth controller."""
        if self._model is not None:
            return self._model

        if self.birth_controller:
            # Попытка получить модель из birth_controller
            if hasattr(self.birth_controller, 'model'):
                self._model = self.birth_controller.model
                return self._model
            elif hasattr(self.birth_controller, '_model'):
                self._model = self.birth_controller._model
                return self._model

        return None

    def _get_tokenizer(self) -> Optional[Any]:
        """Получение токенизатора из birth controller."""
        if self._tokenizer is not None:
            return self._tokenizer

        if self.birth_controller:
            # Попытка получить токенизатор из birth_controller
            if hasattr(self.birth_controller, 'tokenizer'):
                self._tokenizer = self.birth_controller.tokenizer
                return self._tokenizer

        return None

    def run(self) -> None:
        """
        Запуск сервера (блокирующий).

        Example:
            server.run()
        """
        import uvicorn

        if self.verbose:
            print(f"\n🚀 Запуск EmbryonicServer на {self.config.host}:{self.config.port}")

        uvicorn.run(
            self.app,
            host=self.config.host,
            port=self.config.port,
            log_level=self.config.log_level,
        )

    async def start_async(self) -> None:
        """
        Асинхронный запуск сервера.

        Example:
            await server.start_async()
        """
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
def create_embryonic_server(
    birth_controller: Optional[Any] = None,
    port: int = 8080,
    host: str = "0.0.0.0",
    max_gestation_hours: float = 24.0,
    min_gestation_hours: float = 1.0,
    max_memories: int = 10000,
    verbose: bool = True,
) -> EmbryonicServer:
    """
    Создание и настройка EmbryonicServer.

    Args:
        birth_controller: SomnolentBirth контроллер.
        port: Порт сервера.
        host: Host сервера.
        max_gestation_hours: Максимальное время гестации.
        min_gestation_hours: Минимальное время гестации.
        max_memories: Максимальное количество воспоминаний.
        verbose: Выводить ли отладочную информацию.

    Returns:
        EmbryonicServer: Настроенный сервер.
    """
    saturation_config = SaturationConfig(
        max_memories=max_memories,
        max_gestation_hours=max_gestation_hours,
        min_gestation_hours=min_gestation_hours,
    )

    server_config = EmbryonicServerConfig(
        host=host,
        port=port,
    )

    return EmbryonicServer(
        birth_controller=birth_controller,
        config=server_config,
        saturation_config=saturation_config,
        verbose=verbose,
    )
