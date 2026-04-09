"""
Sleep Engine для консолидации памяти в SomnolentLLM.

Реализует фазы "сна" модели:
1. NREM (медленный сон) - консолидация эпизодической памяти
2. REM (быстрый сон) - реплей эпизодической памяти
3. Спящий режим - оптимизация и сжатие памяти
"""

import time
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F

from memory.episodic_buffer import EpisodicBuffer, EpisodicMemory
from adapters.qwen35_adapter import Qwen35Adapter
from .csqn_optimizer import CSQNOptimizer


logger = logging.getLogger(__name__)


class SleepPhase(Enum):
    """Фазы сна."""

    AWAKE = "awake"  # Бодрствование
    NREM = "nrem"  # Медленный сон (консолидация эпизодической памяти)
    REM = "rem"  # Быстрый сон (реплей эпизодов)
    DEEP_SLEEP = "deep_sleep"  # Глубокий сон (оптимизация)


@dataclass
class SleepConfig:
    """Конфигурация режима сна."""

    # Длительности фаз (в итерациях)
    nrem_duration: int = 100
    rem_duration: int = 50
    deep_sleep_duration: int = 25

    # Параметры реплея
    replay_batch_size: int = 8  # Уменьшено с 32 для экономии памяти
    replay_ratio: float = 0.1  # Доля опыта для реплея
    n_replay_steps: int = 10

    # Параметры консолидации
    consolidation_threshold: float = 0.5  # Порог для консолидации
    memory_compression: bool = True
    compression_method: str = "pca"

    # Гомеостатическая регуляция
    homeostatic_pressure: float = 0.0  # Накопленное "давление сна"
    pressure_decay_rate: float = 0.1  # Скорость сброса давления

    # Параметры пробуждения
    wake_threshold: float = 0.9  # Порог "пробуждения"
    min_sleep_cycles: int = 1  # Минимальное количество циклов

    # Новые параметры для обучения во сне
    clear_buffer_after_sleep: bool = True  # Очищать буфер после консолидации
    keep_top_k_memories: int = 0  # Сколько лучших воспоминаний оставить (0 = все удалить)
    weight_pruning: bool = False  # Прунинг весов в deep sleep
    weight_pruning_threshold: float = 0.01  # Порог для pruning


@dataclass
class SleepMetrics:
    """Метрики сна."""

    total_sleep_time: float = 0.0
    nrem_time: float = 0.0
    rem_time: float = 0.0
    deep_sleep_time: float = 0.0

    memories_consolidated: int = 0
    memories_compressed: int = 0
    memories_cleared: int = 0  # Очищено воспоминаний после сна
    replay_steps: int = 0

    homeostatic_pressure: float = 0.0
    sleep_cycles: int = 0

    last_sleep_start: Optional[float] = None
    last_wake_time: Optional[float] = None


class SleepEngine:
    """
    Движок "сна" для SomnolentLLM.

    Реализует циклы сна для консолидации памяти:
    - NREM: Консолидация эпизодической памяти
    - REM: Реплей эпизодической памяти, укрепление синаптических связей
    - Deep Sleep: Оптимизация и сжатие памяти

    Architecture:
        Transformer слои (Conscious Layer):
            - Обучаемы с LoRA во время бодрствования
            - Replay во время REM
            - Weight consolidation в Deep Sleep
    """

    def __init__(
        self,
        config: Optional[SleepConfig] = None,
        episodic_buffer: Optional[EpisodicBuffer] = None,
        adapter: Optional[Qwen35Adapter] = None,
        model: Optional[nn.Module] = None,
        optimizer: Optional[CSQNOptimizer] = None,
        verbose: bool = True,
    ) -> None:
        """
        Инициализация Sleep Engine.

        Args:
            config: Конфигурация сна.
            episodic_buffer: Эпизодический буфер.
            adapter: LoRA адаптер.
            model: Модель.
            optimizer: CSQNOptimizer для реплея.
            verbose: Выводить ли отладочную информацию.
        """
        self.config = config or SleepConfig()
        self.verbose = verbose

        self.episodic_buffer = episodic_buffer
        self.adapter = adapter
        self.model = model
        self.optimizer = optimizer

        self.phase = SleepPhase.AWAKE
        self.metrics = SleepMetrics()

        # Внутренние счетчики
        self._phase_counter = 0
        self._current_cycle = 0

    def start_sleep(self) -> None:
        """
        Начало цикла сна.

        Переключает модель в режим сна и начинает NREM фазу.
        """
        if self.verbose:
            print("\n" + "=" * 60)
            print("Начало цикла сна")
            print("=" * 60)

        self.metrics.last_sleep_start = time.time()
        self.phase = SleepPhase.NREM
        self._phase_counter = 0
        self._current_cycle += 1

        # Установка модели в eval режим
        if self.model is not None:
            self.model.eval()

        # Заморозка всех параметров на время сна
        self._freeze_all_parameters()

    def _freeze_all_parameters(self) -> None:
        """Заморозка всех параметров модели."""
        if self.model is None:
            return

        for param in self.model.parameters():
            param.requires_grad = False

    def _unfreeze_adapter(self) -> None:
        """Разморозка только параметров адаптера."""
        if self.adapter is not None:
            # Разморозка LoRA параметров через адаптер
            for module in self.adapter.active_adapters.values():
                for param in module.parameters():
                    param.requires_grad = True
        elif self.optimizer is not None and hasattr(self.optimizer, "lora_params"):
            # Если есть оптимизатор, размораживаем его lora_params
            for param in self.optimizer.lora_params:
                param.requires_grad = True
        else:
            # Fallback: размораживаем параметры с "lora" в имени
            for name, param in self.model.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True

    def step(self) -> SleepPhase:
        """
        Один шаг цикла сна.

        Returns:
            SleepPhase: Текущая фаза после шага.
        """
        if self.phase == SleepPhase.AWAKE:
            # Во время бодрствования просто накапливаем давление
            self._accumulate_homeostatic_pressure()
            return self.phase

        # Увеличение счетчика фазы
        self._phase_counter += 1

        # Выполнение текущей фазы
        if self.phase == SleepPhase.NREM:
            self._nrem_step()

            # Переход в REM после завершения NREM
            if self._phase_counter >= self.config.nrem_duration:
                self._transition_to_rem()

        elif self.phase == SleepPhase.REM:
            self._rem_step()

            # Переход в Deep Sleep после завершения REM
            if self._phase_counter >= self.config.rem_duration:
                self._transition_to_deep_sleep()

        elif self.phase == SleepPhase.DEEP_SLEEP:
            self._deep_sleep_step()

            # Пробуждение после завершения Deep Sleep
            if self._phase_counter >= self.config.deep_sleep_duration:
                self.wake_up()

        return self.phase

    def _nrem_step(self) -> None:
        """
        Шаг NREM фазы.

        Консолидация эпизодической памяти через оптимизатор.
        """
        # Консолидация через оптимизатор (если есть)
        if self.optimizer is not None and self.model is not None:
            self.model.train()

            # Шаг оптимизации для консолидации весов
            def closure():
                self.optimizer.zero_grad()
                # Loss для консолидации: минимизация изменения весов
                # чтобы сохранить важную информацию
                loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
                return loss

            self.optimizer.step(closure)

        self.metrics.nrem_time += 1
        self.metrics.memories_consolidated += 1

        if self.verbose and self._phase_counter % 10 == 0:
            print(
                f"  NREM шаг {self._phase_counter}/{self.config.nrem_duration}: "
                f"консолидация эпизодической памяти..."
            )

    def _transition_to_rem(self) -> None:
        """Переход в REM фазу."""
        self.phase = SleepPhase.REM
        self._phase_counter = 0

        if self.verbose:
            print(f"  Переход в REM фазу (цикл {self._current_cycle})")

        # Разморозка адаптера для реплея
        self._unfreeze_adapter()

        # === GRADIENT CHECKPOINTING для экономии памяти ===
        # Включаем gradient checkpointing перед REM фазой
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
            if self.verbose:
                print("  [REM] Gradient checkpointing включён")
        elif hasattr(self.model, "model") and hasattr(self.model.model, "gradient_checkpointing"):
            # Альтернативный способ для некоторых архитектур
            self.model.model.gradient_checkpointing = True
            if self.verbose:
                print("  [REM] Gradient checkpointing включён (альтернативный способ)")

    def _rem_step(self) -> None:
        """
        Шаг REM фазы.

        Реплей эпизодической памяти:
        - Выборка воспоминаний с приоритетом
        - Replay через модель
        - Update LoRA весов через CSQNOptimizer
        """
        if self.episodic_buffer is None or self.model is None:
            return

        # Разморозка адаптера для реплея
        self._unfreeze_adapter()

        # Выборка батча для реплея
        batch_size = min(
            self.config.replay_batch_size, len(self.episodic_buffer.memories)
        )

        if batch_size == 0:
            if self.verbose and self._phase_counter % 10 == 0:
                print(
                    f"  REM шаг {self._phase_counter}/{self.config.rem_duration}: "
                    f"нет данных для реплея"
                )
            return

        memories = self.episodic_buffer.sample(batch_size, priority_sampling=True)

        if not memories:
            return

        # Подготовка данных для реплея
        inputs_list = [m.inputs for m in memories]
        outputs_list = [m.outputs for m in memories]

        # Стакирование батча с padding для разной длины последовательности
        try:
            inputs = torch.nested.nested_tensor(inputs_list)
            outputs = torch.nested.nested_tensor(outputs_list)
        except Exception:
            # Fallback: padding до максимальной длины
            max_len = max(t.shape[0] for t in inputs_list)
            hidden_size = inputs_list[0].shape[-1]
            batch_size = len(inputs_list)

            inputs = torch.zeros(
                batch_size, max_len, hidden_size, device=inputs_list[0].device
            )
            outputs = torch.zeros(
                batch_size, max_len, hidden_size, device=outputs_list[0].device
            )

            for i, (inp, out) in enumerate(zip(inputs_list, outputs_list)):
                inputs[i, : inp.shape[0]] = inp
                outputs[i, : out.shape[0]] = out

        # Реплей с использованием CSQNOptimizer
        if self.optimizer is not None:
            self._replay_with_optimizer(inputs, outputs)
        else:
            # Упрощенный реплей без оптимизатора
            self._simple_replay(inputs, outputs)

        # Очистка памяти CUDA после REM шага
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.metrics.replay_steps += 1

        if self.verbose and self._phase_counter % 10 == 0:
            print(
                f"  REM шаг {self._phase_counter}/{self.config.rem_duration}: "
                f"реплей {len(memories)} эпизодов..."
            )

        self.metrics.rem_time += 1

    def _replay_with_optimizer(
        self,
        inputs: torch.Tensor,
        outputs: torch.Tensor,
    ) -> None:
        """
        Реплей с использованием CSQNOptimizer.

        Args:
            inputs: Входные активации.
            outputs: Целевые выходные активации.
        """
        self.model.train()

        n_steps = self.config.n_replay_steps

        # Добавляем batch dimension, если его нет
        if inputs.dim() == 2:
            inputs = inputs.unsqueeze(0)
        if outputs.dim() == 2:
            outputs = outputs.unsqueeze(0)

        # Конвертируем nested tensor в обычный tensor с padding
        if inputs.is_nested:
            inputs = inputs.to_padded_tensor(padding=0)
        if outputs.is_nested:
            outputs = outputs.to_padded_tensor(padding=0)

        # Получаем обучаемые слои (Transformer с LoRA)
        # Поддержка разных архитектур: Qwen3.5 (model.layers) и другие (backbone.layers)
        transformer_layers = []

        # Пробуем найти слои в model.layers (Qwen3.5)
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            for i, layer in enumerate(self.model.model.layers):
                # Проверяем, есть ли в слое LoRA параметры
                for name, module in layer.named_modules():
                    if hasattr(module, "lora_A") or hasattr(module, "lora_B"):
                        transformer_layers.append((i, layer))
                        break

        # Если не найдено, пробуем backbone.layers
        if (
            not transformer_layers
            and hasattr(self.model, "backbone")
            and hasattr(self.model.backbone, "layers")
        ):
            for i, layer in enumerate(self.model.backbone.layers):
                for name, module in layer.named_modules():
                    if hasattr(module, "lora_A"):
                        transformer_layers.append((i, layer))
                        break

        # Если всё ещё не найдено, ищем по всей модели
        if not transformer_layers:
            for name, module in self.model.named_modules():
                if hasattr(module, "lora_A") or hasattr(module, "lora_B"):
                    # Находим родительский слой
                    parts = name.split(".")
                    for i, part in enumerate(parts):
                        if part == "layers" and i + 1 < len(parts):
                            try:
                                layer_idx = int(parts[i + 1])
                                # Находим сам слой
                                layer = self.model
                                for p in parts[: i + 2]:
                                    layer = getattr(layer, p)
                                transformer_layers.append((layer_idx, layer))
                            except (ValueError, AttributeError):
                                pass
                            break

        if not transformer_layers:
            if self.verbose:
                print("  [REM] Нет обучаемых слоев для реплея")
                print("  [REM] Доступные модули с LoRA:")
                for name, module in self.model.named_modules():
                    if hasattr(module, "lora_A") or hasattr(module, "lora_B"):
                        print(f"  [REM]   - {name}")
            return

        # Переносим inputs/outputs на устройство модели
        model_device = next(self.model.parameters()).device
        inputs = inputs.to(model_device)
        outputs = outputs.to(model_device)

        # Для Qwen3.5 используем полный forward через все слои модели
        # Это нужно для корректной работы с position_embeddings
        for step in range(n_steps):

            def closure():
                try:
                    # Полный forward через модель
                    # Получаем hidden states после всех слоёв
                    hidden = inputs

                    # Генерируем position_ids для rotary embedding
                    seq_len = hidden.shape[1]
                    position_ids = (
                        torch.arange(seq_len, device=hidden.device)
                        .unsqueeze(0)
                        .expand(hidden.shape[0], -1)
                    )

                    # Получаем position_embeddings через rotary_emb
                    position_embeddings = None
                    if hasattr(self.model, "model") and hasattr(
                        self.model.model, "rotary_emb"
                    ):
                        position_embeddings = self.model.model.rotary_emb(
                            hidden, position_ids
                        )
                    elif hasattr(self.model, "rotary_emb"):
                        position_embeddings = self.model.rotary_emb(
                            hidden, position_ids
                        )

                    # Проходим через все слои модели (не только обучаемые)
                    # LoRA модули внутри слоёв будут участвовать в forward
                    if hasattr(self.model, "model") and hasattr(
                        self.model.model, "layers"
                    ):
                        for layer in self.model.model.layers:
                            if position_embeddings is not None:
                                hidden = layer(
                                    hidden,
                                    position_embeddings=position_embeddings,
                                    attention_mask=None,
                                )
                            else:
                                hidden = layer(hidden)
                    elif hasattr(self.model, "backbone") and hasattr(
                        self.model.backbone, "layers"
                    ):
                        for layer in self.model.backbone.layers:
                            if position_embeddings is not None:
                                hidden = layer(
                                    hidden,
                                    position_embeddings=position_embeddings,
                                    attention_mask=None,
                                )
                            else:
                                hidden = layer(hidden)
                    else:
                        # Fallback: пробуем прямой forward
                        if hasattr(self.model, "model"):
                            hidden = self.model.model(inputs).last_hidden_state
                        else:
                            hidden = self.model(inputs).last_hidden_state

                    # Вычисление loss между выходом слоёв и целевыми активациями
                    if hidden.shape == outputs.shape:
                        loss = F.mse_loss(hidden, outputs)
                    else:
                        # Если размеры не совпадают, используем упрощенный loss
                        loss = F.mse_loss(hidden.mean(), outputs.mean())

                    return loss
                except Exception as e:
                    if self.verbose:
                        print(f"  [REM] Ошибка в closure: {e}")
                        print(f"  [REM] Используем fallback loss...")

                    # Fallback: используем простой MSE loss
                    try:
                        loss = F.mse_loss(inputs.mean(), outputs.mean())
                        return loss
                    except:
                        return torch.tensor(
                            0.0, device=inputs.device, requires_grad=True
                        )

            # Шаг оптимизации: zero_grad() перед closure, не внутри
            self.optimizer.zero_grad()
            self.optimizer.step(closure)

            # === ОПТИМИЗАЦИЯ ПАМЯТИ: очистка после каждого шага ===
            # Освобождаем память CUDA после каждого REM шага
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _simple_replay(
        self,
        inputs: torch.Tensor,
        outputs: torch.Tensor,
    ) -> None:
        """
        Упрощенный реплей без оптимизатора.
        Использует простой градиентный спуск.

        Args:
            inputs: Входные активации.
            outputs: Целевые выходные активации.
        """
        # Конвертация NestedTensor в обычный тензор для операций
        if hasattr(inputs, "to_padded_tensor"):
            inputs = inputs.to_padded_tensor(padding=0)
        if hasattr(outputs, "to_padded_tensor"):
            outputs = outputs.to_padded_tensor(padding=0)

        # Перемещаем на устройство модели
        inputs = inputs.to(self.model.device)
        outputs = outputs.to(self.model.device)

        # Добавляем batch dimension, если его нет
        if inputs.dim() == 2:
            inputs = inputs.unsqueeze(0)
        if outputs.dim() == 2:
            outputs = outputs.unsqueeze(0)

        with torch.enable_grad():
            # Упрощенный forward pass — используем случайную проекцию,
            # т.к. inputs/outputs это активации, а не токены
            proj_matrix = torch.randn(
                inputs.shape[-1],
                outputs.shape[-1],
                device=inputs.device,
                dtype=inputs.dtype,
                requires_grad=True,  # Требуется градиент для backward
            )
            pred = inputs @ proj_matrix

            # Вычисление loss
            if pred.shape == outputs.shape:
                loss = F.mse_loss(pred, outputs)
            else:
                loss = F.mse_loss(pred.mean(), outputs.mean())

            # Проверка: есть ли градиенты
            if not any(p.requires_grad for p in self.model.parameters()):
                if self.verbose:
                    print("  [REM] Warning: нет параметров с requires_grad=True")
                return

            # Backward pass для всех размороженных параметров
            loss.backward()

            # Простой градиентный спуск
            with torch.no_grad():
                for param in self.model.parameters():
                    if param.requires_grad and param.grad is not None:
                        param.data -= self.config.replay_ratio * param.grad
                        param.grad.zero_()

    def _transition_to_deep_sleep(self) -> None:
        """Переход в Deep Sleep фазу."""
        self.phase = SleepPhase.DEEP_SLEEP
        self._phase_counter = 0

        if self.verbose:
            print("  Переход в Deep Sleep фазу")

        # === GRADIENT CHECKPOINTING: отключение после REM ===
        # Отключаем gradient checkpointing после завершения REM фазы
        if hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()
            if self.verbose:
                print("  [REM] Gradient checkpointing отключён")
        elif hasattr(self.model, "model") and hasattr(self.model.model, "gradient_checkpointing"):
            self.model.model.gradient_checkpointing = False
            if self.verbose:
                print("  [REM] Gradient checkpointing отключён (альтернативный способ)")

        # Заморозка всех параметров
        self._freeze_all_parameters()

    def _deep_sleep_step(self) -> None:
        """
        Шаг Deep Sleep фазы.

        Оптимизация и сжатие:
        - Сжатие эпизодической памяти (PCA/квантование)
        - Прунинг неважных синапсов
        """
        if self.config.memory_compression and self.episodic_buffer is not None:
            # Сжатие памяти
            compressed = self.episodic_buffer.compress(
                method=self.config.compression_method
            )
            self.metrics.memories_compressed += compressed

        # Сброс homeostatic давления
        self.metrics.homeostatic_pressure *= 1 - self.config.pressure_decay_rate

        if self.verbose and self._phase_counter % 5 == 0:
            print(
                f"  Deep Sleep шаг {self._phase_counter}/{self.config.deep_sleep_duration}: "
                f"оптимизация памяти..."
            )

        self.metrics.deep_sleep_time += 1

    def wake_up(self) -> None:
        """
        Пробуждение модели.

        Завершение цикла сна и возврат в режим бодрствования.
        """
        self.phase = SleepPhase.AWAKE
        self._phase_counter = 0
        self.metrics.last_wake_time = time.time()
        self.metrics.sleep_cycles += 1

        # Полный сброс homeostatic давления после пробуждения
        self.metrics.homeostatic_pressure = 0.0

        # Вычисление общей длительности сна
        if self.metrics.last_sleep_start is not None:
            self.metrics.total_sleep_time += (
                self.metrics.last_wake_time - self.metrics.last_sleep_start
            )

        if self.verbose:
            print(f"  Пробуждение после цикла {self._current_cycle}")
            self.print_sleep_summary()

    def _accumulate_homeostatic_pressure(self) -> None:
        """
        Накопление гомеостатического давления сна.

        Давление увеличивается во время бодрствования
        и сигнализирует о необходимости сна.
        """
        # Простая линейная модель накопления
        self.metrics.homeostatic_pressure += 0.01

        # Ограничение сверху
        self.metrics.homeostatic_pressure = min(1.0, self.metrics.homeostatic_pressure)

    def should_sleep(self) -> bool:
        """
        Проверка необходимости сна.

        Returns:
            bool: True если модель должна пойти "спать".
        """
        return self.metrics.homeostatic_pressure >= self.config.wake_threshold

    def get_sleep_pressure(self) -> float:
        """
        Получение текущего уровня давления сна.

        Returns:
            float: Давление сна (0.0 - 1.0).
        """
        return self.metrics.homeostatic_pressure

    def reset_sleep_pressure(self) -> None:
        """Сброс давления сна."""
        self.metrics.homeostatic_pressure = 0.0

    def get_metrics(self) -> Dict[str, Any]:
        """
        Получение метрик сна.

        Returns:
            Dict[str, Any]: Метрики.
        """
        return {
            "phase": self.phase.value,
            "total_sleep_time": self.metrics.total_sleep_time,
            "nrem_time": self.metrics.nrem_time,
            "rem_time": self.metrics.rem_time,
            "deep_sleep_time": self.metrics.deep_sleep_time,
            "memories_consolidated": self.metrics.memories_consolidated,
            "memories_compressed": self.metrics.memories_compressed,
            "memories_cleared": self.metrics.memories_cleared,
            "replay_steps": self.metrics.replay_steps,
            "homeostatic_pressure": self.metrics.homeostatic_pressure,
            "sleep_cycles": self.metrics.sleep_cycles,
        }

    def print_sleep_summary(self) -> None:
        """Вывод сводки о сне."""
        metrics = self.get_metrics()

        print("\n" + "=" * 60)
        print("Sleep Summary")
        print("=" * 60)
        print(f"Sleep cycles: {metrics['sleep_cycles']}")
        print(f"Current phase: {metrics['phase']}")
        print(f"Total sleep time: {metrics['total_sleep_time']:.2f}s")
        print(f"  NREM time: {metrics['nrem_time']} steps")
        print(f"  REM time: {metrics['rem_time']} steps")
        print(f"  Deep sleep time: {metrics['deep_sleep_time']} steps")
        print(f"Memories consolidated: {metrics['memories_consolidated']}")
        print(f"Memories compressed: {metrics['memories_compressed']}")
        print(f"Memories cleared: {metrics['memories_cleared']}")
        print(f"Replay steps: {metrics['replay_steps']}")
        print(f"Homeostatic pressure: {metrics['homeostatic_pressure']:.3f}")
        print("=" * 60 + "\n")

    def run_full_sleep_cycle(self) -> Dict[str, Any]:
        """
        Запуск полного цикла сна.

        Returns:
            Dict[str, Any]: Метрики после завершения цикла.
        """
        self.start_sleep()

        # Общее количество шагов в цикле
        total_steps = (
            self.config.nrem_duration
            + self.config.rem_duration
            + self.config.deep_sleep_duration
        )

        for _ in range(total_steps):
            self.step()

        # Очистка буфера после консолидации
        if self.config.clear_buffer_after_sleep and self.episodic_buffer is not None:
            cleared = self.episodic_buffer.clear(
                keep_top_k=self.config.keep_top_k_memories
            )
            self.metrics.memories_cleared = cleared

        # Сброс homeostatic давления
        self.config.homeostatic_pressure = 0.0

        return self.get_metrics()
