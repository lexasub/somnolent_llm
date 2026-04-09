"""
Embryonic HTTP Server для "Живого Эмбриона".

API Endpoints:
- GET /embryo/status — Состояние насыщения (saturation)
- POST /embryo/feed — Закормить эмбриона данными
- POST /embryo/birth — Искусственные роды (force awaken)
- WS /embryo/stream — WebSocket для live-потока (пуповина)

Example:
    # Запуск сервера
    python3 -m servers.embryonic_server --port 8080
    
    # Кормление через API
    curl -X POST http://localhost:8080/embryo/feed \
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
from typing import Optional, Dict, Any
from dataclasses import dataclass

import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from core.embryonic_server import EmbryonicServer as CoreEmbryonicServer, EmbryonicServerConfig, PrenatalInput
from core.saturation_monitor import EmbryonicSaturation, SaturationConfig


# === CONFIGURATION ===
@dataclass
class EmbryonicServerConfig:
    """Конфигурация embryonic сервера."""

    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "info"
    max_queue_size: int = 1000
    auto_birth: bool = True
    min_gestation_hours: float = 1.0
    max_gestation_hours: float = 12.0
    max_memories: int = 10000
    entropy_threshold: float = 0.1

    @classmethod
    def from_yaml(cls, path: str) -> "EmbryonicServerConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        embryonic_config = data.get("embryonic_mode", {})

        return cls(
            host=data.get("host", "0.0.0.0"),
            port=embryonic_config.get("port", 8080),
            log_level=data.get("log_level", "info"),
            max_queue_size=1000,
            auto_birth=embryonic_config.get("auto_birth", True),
            min_gestation_hours=embryonic_config.get("min_gestation_hours", 1.0),
            max_gestation_hours=embryonic_config.get("max_gestation_hours", 12.0),
            max_memories=embryonic_config.get("max_memories", 10000),
            entropy_threshold=embryonic_config.get("entropy_threshold", 0.1),
        )


# === SERVER CLASS ===
class EmbryonicServer:
    """
    Embryonic HTTP Server для "Живого Эмбриона".

    Attributes:
        config: Конфигурация сервера.
        saturation_monitor: Монитор насыщения.
        birth_controller: SomnolentLLM модель (для переваривания).
        app: FastAPI приложение.
    """

    def __init__(
        self,
        config: Optional[EmbryonicServerConfig] = None,
        birth_controller: Optional[Any] = None,
        verbose: bool = True,
    ) -> None:
        self.config = config or EmbryonicServerConfig()
        self.verbose = verbose
        self.birth_controller = birth_controller

        # Монитор насыщения
        saturation_config = SaturationConfig(
            max_memories=self.config.max_memories,
            entropy_threshold=self.config.entropy_threshold,
            min_gestation_hours=self.config.min_gestation_hours,
            max_gestation_hours=self.config.max_gestation_hours,
        )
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

        if verbose:
            print("=" * 60)
            print("EmbryonicServer инициализирован")
            print(f"  Host: {self.config.host}")
            print(f"  Port: {self.config.port}")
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
        app.add_api_route("/embryo/status", self._status, methods=["GET"])
        app.add_api_route("/embryo/feed", self._feed, methods=["POST"])
        app.add_api_route("/embryo/birth", self._birth, methods=["POST"])
        app.add_api_websocket_route("/embryo/stream", self._websocket_stream)

        return app

    async def _status(self) -> Dict[str, Any]:
        """
        GET /embryo/status — Статус эмбриона.

        Returns:
            Dict[str, Any]: Статус.
        """
        status = self.saturation_monitor.get_status()

        # Добавление информации о буфере
        memories_stored = 0
        if self.birth_controller and hasattr(self.birth_controller, 'episodic_buffer'):
            try:
                memories_stored = len(self.birth_controller.episodic_buffer.memories)
            except:
                pass

        return {
            **status,
            "memories_stored": memories_stored,
            "buffer_capacity": self.config.max_memories,
        }

    async def _feed(self, data: PrenatalInput) -> Dict[str, Any]:
        """
        POST /embryo/feed — Закормить эмбриона данными.

        Args:
            data: Данные для кормления.

        Returns:
            Dict[str, Any]: Результат.
        """
        # Проверка насыщения
        if self.saturation_monitor.is_full():
            return {
                "accepted": False,
                "saturation": self.saturation_monitor.level,
                "message": "Embryo saturated. Ready for birth.",
            }

        # Проверка переполнения очереди (backpressure)
        if self.ingestion_queue.full():
            return {
                "accepted": False,
                "saturation": self.saturation_monitor.level,
                "queue_size": self.ingestion_queue.qsize(),
                "message": "Ingestion queue full. Try again later.",
            }

        # Постановка в очередь
        await self.ingestion_queue.put(data)

        # Запуск переваривания
        if not self.is_digesting:
            asyncio.create_task(self._digest_loop())

        return {
            "accepted": True,
            "saturation": self.saturation_monitor.level,
            "queue_size": self.ingestion_queue.qsize(),
        }

    async def _birth(self, background_tasks: BackgroundTasks, force: bool = False) -> Dict[str, Any]:
        """
        POST /embryo/birth — Искусственное родоразрешение.

        Args:
            force: Принудительные роды (игнорировать насыщение).

        Returns:
            Dict[str, Any]: Результат.
        """
        if not force and not self.saturation_monitor.is_full():
            status = self.saturation_monitor.get_status()
            return {
                "status": "error",
                "message": f"Embryo not saturated yet (saturation: {status['saturation_level']:.2%}, gestation: {status['gestation_hours']:.2f}h)",
                "saturation": status["saturation_level"],
                "gestation_hours": status["gestation_hours"],
                "ready_for_birth": status["ready_for_birth"],
            }

        # Запуск родов
        if self.verbose:
            print("\n🚀 Запуск процесса рождения...")

        if self.birth_controller and hasattr(self.birth_controller, 'awaken'):
            try:
                model = await self.birth_controller.awaken()
                
                # Сохранение модели
                import torch
                output_path = "./output/born_model.pt"
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                
                # Сохраняем состояние модели + адаптера
                save_state = {
                    "model_state_dict": model.state_dict(),
                    "adapter_state_dict": self.birth_controller.adapter.get_adapter_state(),
                    "saturation": self.saturation_monitor.level,
                    "total_samples": self.saturation_monitor.total_samples,
                }
                torch.save(save_state, output_path)
                
                if self.verbose:
                    print(f"💾 Модель сохранена в {output_path}")
                
                return {
                    "status": "born",
                    "model_path": output_path,
                    "saturation": self.saturation_monitor.level,
                    "force_birth": force,
                }
            except Exception as e:
                if self.verbose:
                    print(f"❌ Ошибка при рождении: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        else:
            # Birth controller не подключён — симуляция
            if self.verbose:
                print("⚠️  Birth controller не подключён, симуляция родов...")

            return {
                "status": "birth_initiated",
                "saturation": self.saturation_monitor.level,
                "force_birth": force,
                "message": "Birth process initiated",
            }

    async def _websocket_stream(self, websocket: WebSocket):
        """
        WS /embryo/stream — WebSocket для live-потока данных (пуповина).

        Поддерживает backpressure (сброс данных при переполнении).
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
                if self.verbose:
                    print(f"  🔄 Digesting: {data.text[:50]}...")
                await self._digest(data)

        finally:
            self.is_digesting = False
            if self.verbose:
                print(f"  ✅ Digest loop finished, queue empty: {self.ingestion_queue.empty()}")

    async def _digest(self, data: PrenatalInput) -> Optional[float]:
        """
        Переваривание данных (async).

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

            # 2. Вычисление surprise через LOSS (prediction error)
            with torch.no_grad():
                # Forward pass для вычисления loss
                outputs = model(input_ids=tokens, labels=tokens)
                loss = outputs.loss.item()
                
                # Loss-based surprise (как в inference фазе)
                surprise = min(1.0, loss / 10.0)  # Нормализация: loss=10 → surprise=1.0

            # 3. Сохранение в эпизодический буфер (если есть)
            if self.birth_controller and hasattr(self.birth_controller, 'episodic_buffer'):
                try:
                    # Получение hidden states для сохранения
                    hidden = self._get_hidden_states(model, tokens)
                    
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

            if self.verbose:
                print(f"  🧠 Surprise: {surprise:.4f} (loss={loss:.2f}) | Source: {data.source}")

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

    def _get_model(self) -> Optional[Any]:
        """Получение модели из birth controller."""
        if self.birth_controller:
            if hasattr(self.birth_controller, 'model'):
                return self.birth_controller.model
            elif hasattr(self.birth_controller, '_model'):
                return self.birth_controller._model
        return None

    def _get_tokenizer(self) -> Optional[Any]:
        """Получение токенизатора из birth controller."""
        if self.birth_controller:
            if hasattr(self.birth_controller, 'tokenizer'):
                return self.birth_controller.tokenizer
        return None

    def run(self) -> None:
        """Запуск сервера (блокирующий)."""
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
def create_embryonic_app(
    config: Optional[EmbryonicServerConfig] = None,
    birth_controller: Optional[Any] = None,
    verbose: bool = True,
) -> FastAPI:
    """
    Создание и настройка EmbryonicServer.

    Args:
        config: Конфигурация.
        birth_controller: SomnolentLLM модель.
        verbose: Выводить ли отладочную информацию.

    Returns:
        FastAPI: Настроенное приложение.
    """
    server = EmbryonicServer(
        config=config,
        birth_controller=birth_controller,
        verbose=verbose,
    )
    return server.app


# === MAIN ===
def main():
    """Запуск сервера."""
    import argparse

    parser = argparse.ArgumentParser(description="SomnolentLLM Embryonic HTTP Server")
    parser.add_argument("--config", type=str, default="server_config.yaml", help="Путь к конфигу")
    parser.add_argument("--host", type=str, default=None, help="Host для сервера")
    parser.add_argument("--port", type=int, default=None, help="Port для сервера")
    args = parser.parse_args()

    # Загрузка конфигурации
    config_path = args.config
    if os.path.exists(config_path):
        config = EmbryonicServerConfig.from_yaml(config_path)
    else:
        config = EmbryonicServerConfig()

    # Переопределение из аргументов
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port

    # Создание и запуск сервера
    server = EmbryonicServer(config=config, verbose=True)
    server.run()


if __name__ == "__main__":
    main()
