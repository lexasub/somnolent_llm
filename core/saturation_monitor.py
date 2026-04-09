"""
Saturation Monitor для "Живого Эмбриона".

Определяет, когда эмбрион "наелся" и готов родиться.
Как плод в утробе — когда заканчивается место или "созревает".

Критерии насыщения:
1. Энтропия перестала падать (перенасыщение информацией)
2. Переполнение эпизодического буфера
3. Максимальное время гестации
4. Минимальное время гестации (нельзя родить слишком рано)
"""

import time
import torch
import numpy as np
from collections import deque
from typing import Optional, Dict, Any, Deque
from dataclasses import dataclass, field


@dataclass
class SaturationConfig:
    """Конфигурация монитора насыщения."""

    max_memories: int = 10000  # Ёмкость эпизодической памяти
    entropy_threshold: float = 0.1  # Перестаём удивляться
    min_gestation_hours: float = 1.0  # Минимальная "беременность"
    max_gestation_hours: float = 24.0  # Максимум (иначе кесарево)
    surprise_decay: float = 0.99  # Затухание surprise со временем
    learning_rate_multiplier: float = 1.0  # Глобальный множитель LR

    # Эмоциональные модификаторы
    emotional_modifiers: Dict[str, float] = field(default_factory=lambda: {
        "stress": 1.5,    # Стресс ускоряет обучение (кортизол)
        "joy": 1.2,       # Радость умеренно ускоряет
        "calm": 0.8,      # Расслабление — slower learning
        "fear": 1.3,      # Страх ускоряет
        "neutral": 1.0,   # Нейтрально
    })


class EmbryonicSaturation:
    """
    Монитор насыщения эмбриона.

    Определяет готовность к "рождению" на основе:
    - Энтропии (перплексии) данных
    - Заполненности эпизодического буфера
    - Времени гестации
    - Эмоциональной окраски данных

    Example:
        >>> monitor = EmbryonicSaturation()
        >>> hidden = model.get_hidden(tokens)
        >>> surprise = monitor.compute_surprise(hidden)
        >>> monitor.update(surprise, complexity=0.7, emotional_tone="neutral")
        >>> if monitor.is_full():
        ...     print("Эмбрион готов к рождению!")
    """

    def __init__(
        self,
        config: Optional[SaturationConfig] = None,
        verbose: bool = True,
    ) -> None:
        """
        Инициализация монитора насыщения.

        Args:
            config: Конфигурация.
            verbose: Выводить ли отладочную информацию.
        """
        self.config = config or SaturationConfig()
        self.verbose = verbose

        # История энтропии для детекции "насыщения"
        self.entropy_history: Deque[float] = deque(maxlen=100)

        # Время начала гестации
        self.start_time: float = time.time()

        # Общее накопленное удивление (surprise integral)
        self.total_surprise: float = 0.0

        # Текущий уровень surprise (с затуханием)
        self.current_surprise: float = 0.0

        # Счётчик порций данных
        self.total_samples: int = 0

        # Средняя сложность данных
        self.avg_complexity: float = 0.5

        # Флаг готовности к рождению
        self.ready_for_birth: bool = False

        # Эмоциональное состояние (последний тон)
        self.current_emotional_tone: str = "neutral"

        # Множитель learning rate на основе эмоций
        self.current_lr_multiplier: float = 1.0

        # === HABITUATION ===
        # EMA базового уровня surprise (α=0.1 для плавного обновления)
        self.baseline_surprise: float = 0.5
        self.habituation_alpha: float = 0.1

        if verbose:
            print("=" * 60)
            print("EmbryonicSaturation инициализирован")
            print(f"  max_memories: {self.config.max_memories}")
            print(f"  entropy_threshold: {self.config.entropy_threshold}")
            print(f"  min_gestation_hours: {self.config.min_gestation_hours}")
            print(f"  max_gestation_hours: {self.config.max_gestation_hours}")
            print("=" * 60)

    def compute_surprise(self, hidden_states: torch.Tensor) -> float:
        """
        Вычисление уровня "удивления" для данных.

        Использует std hidden states + habituation (привыкание через EMA).
        Surprise снижается для повторяющихся паттернов.

        Args:
            hidden_states: Hidden states модели (batch, seq, hidden).

        Returns:
            float: Уровень surprise (0.0 - 1.0).
        """
        if hidden_states.numel() == 0:
            return 0.0

        # 1. Базовая энтропия (std hidden states)
        std_entropy = torch.std(hidden_states).item()
        raw_entropy = min(1.0, std_entropy / 5.0)

        # Сохранение в историю энтропии
        self.entropy_history.append(raw_entropy)

        # 2. Обновление baseline через EMA
        self.baseline_surprise = (
            (1 - self.habituation_alpha) * self.baseline_surprise +
            self.habituation_alpha * raw_entropy
        )

        # 3. Habituation factor
        # Если текущая энтропия близка к базовой — surprise снижается
        # Если выше — surprise усиливается (новизна!)
        if self.baseline_surprise > 0.01:
            novelty_factor = raw_entropy / self.baseline_surprise
            # Ограничиваем диапазон 0.5 - 1.5
            novelty_factor = max(0.5, min(1.5, novelty_factor))
        else:
            novelty_factor = 1.0

        # 4. Итоговый surprise с учётом привыкания
        surprise = raw_entropy * novelty_factor
        surprise = max(0.0, min(1.0, surprise))  # Нормализация

        return surprise

    def update(
        self,
        surprise: float,
        complexity: float = 0.5,
        emotional_tone: Optional[str] = None,
    ) -> None:
        """
        Обновление уровня насыщения.

        Args:
            surprise: Уровень удивления (0.0 - 1.0).
            complexity: Сложность данных (0.0 - 1.0).
            emotional_tone: Эмоциональная окраска ("stress", "joy", "calm", etc.).
        """
        # Обновление счётчиков
        self.total_samples += 1

        # Скользящее среднее сложности
        self.avg_complexity = (
            self.avg_complexity * (self.total_samples - 1) + complexity
        ) / self.total_samples

        # Обновление текущего surprise с затуханием
        self.current_surprise = (
            self.current_surprise * self.config.surprise_decay
            + surprise * (1 - self.config.surprise_decay)
        )

        # Накопление total surprise
        weighted_surprise = surprise * complexity
        self.total_surprise += weighted_surprise

        # Обновление эмоционального тона
        if emotional_tone:
            self.current_emotional_tone = emotional_tone
            self.current_lr_multiplier = self.config.emotional_modifiers.get(
                emotional_tone, 1.0
            )

        # Проверка зрелости
        if self._check_maturity():
            if not self.ready_for_birth and self.verbose:
                print("\n🎉 Эмбрион достиг зрелости! Готов к рождению.")
            self.ready_for_birth = True

    def _check_maturity(self) -> bool:
        """
        Проверка критериев зрелости эмбриона.

        Returns:
            bool: True если эмбрион готов к рождению.
        """
        elapsed = time.time() - self.start_time
        elapsed_hours = elapsed / 3600.0

        # 1. Минимальное время (нельзя родить слишком рано)
        if elapsed_hours < self.config.min_gestation_hours:
            return False

        # 2. Максимальное время (принудительные роды)
        if elapsed_hours >= self.config.max_gestation_hours:
            if self.verbose:
                print(f"\n⏰ Максимальное время гестации ({self.config.max_gestation_hours}ч) истекло!")
            return True

        # 3. Энтропия перестала падать (перенасыщение информацией)
        if len(self.entropy_history) >= 100:
            recent_entropy = np.mean(list(self.entropy_history)[-20:])
            old_entropy = np.mean(list(self.entropy_history)[:20])

            # Если энтропия не падает — мы "насытились"
            entropy_change = abs(recent_entropy - old_entropy)
            if entropy_change < self.config.entropy_threshold:
                if self.verbose:
                    print(f"\n📊 Энтропия стабилизировалась: {recent_entropy:.4f} (изменение: {entropy_change:.4f})")
                return True

        # 4. Переполнение буфера (как "тесно в утробе")
        # Проверяется внешне через check_buffer_capacity()

        return False

    def check_buffer_capacity(self, current_buffer_size: int) -> bool:
        """
        Проверка заполненности эпизодического буфера.

        Args:
            current_buffer_size: Текущее количество воспоминаний в буфере.

        Returns:
            bool: True если буфер заполнен.
        """
        if current_buffer_size >= self.config.max_memories:
            if self.verbose:
                print(f"\n📦 Буфер переполнен: {current_buffer_size}/{self.config.max_memories}")
            return True
        return False

    @property
    def level(self) -> float:
        """
        Уровень насыщения 0.0 - 1.0.

        Взвешенное среднее:
        - 30% время гестации
        - 40% заполненность буфера
        - 30% накопленное удивление

        Returns:
            float: Уровень насыщения.
        """
        elapsed = time.time() - self.start_time
        elapsed_hours = elapsed / 3600.0

        # Время (нормализовано к min_gestation)
        time_ratio = min(1.0, elapsed_hours / self.config.min_gestation_hours)

        # Накопленное удивление (нормализовано к ожидаемому максимуму)
        expected_max_surprise = self.config.max_gestation_hours * 100  # ~100 samples/hour
        surprise_ratio = min(1.0, self.total_surprise / expected_max_surprise)

        # Взвешенное среднее (буфер проверяется отдельно)
        level = (
            0.3 * time_ratio
            + 0.3 * surprise_ratio
            + 0.4 * (self.current_surprise * self.avg_complexity)
        )

        return min(1.0, level)

    @property
    def gestation_time(self) -> float:
        """Время гестации в секундах."""
        return time.time() - self.start_time

    @property
    def gestation_hours(self) -> float:
        """Время гестации в часах."""
        return self.gestation_time / 3600.0

    def is_full(self) -> bool:
        """
        Проверка насыщения.

        Returns:
            bool: True если эмбрион насытился.
        """
        return self.ready_for_birth

    def get_learning_rate_multiplier(self) -> float:
        """
        Получение множителя learning rate на основе эмоций.

        Returns:
            float: Множитель LR.
        """
        return self.current_lr_multiplier * self.config.learning_rate_multiplier

    def get_status(self) -> Dict[str, Any]:
        """
        Получение статуса насыщения.

        Returns:
            Dict[str, Any]: Статус.
        """
        elapsed_hours = self.gestation_hours

        # Статус энтропии
        entropy_status = "stable"
        if len(self.entropy_history) >= 40:
            recent = np.mean(list(self.entropy_history)[-20:])
            old = np.mean(list(self.entropy_history)[:20:])
            if old - recent > 0.2:
                entropy_status = "decreasing"  # Хороший знак
            elif recent - old > 0.2:
                entropy_status = "increasing"  # Тревожный знак

        return {
            "phase": "prenatal",
            "saturation_level": self.level,
            "gestation_hours": elapsed_hours,
            "total_samples": self.total_samples,
            "total_surprise": self.total_surprise,
            "current_surprise": self.current_surprise,
            "avg_complexity": self.avg_complexity,
            "emotional_tone": self.current_emotional_tone,
            "lr_multiplier": self.current_lr_multiplier,
            "entropy_status": entropy_status,
            "ready_for_birth": self.ready_for_birth,
            "min_gestation_met": elapsed_hours >= self.config.min_gestation_hours,
            "max_gestation_exceeded": elapsed_hours >= self.config.max_gestation_hours,
        }

    def print_status(self) -> None:
        """Вывод статуса в консоль."""
        status = self.get_status()

        print("\n" + "=" * 60)
        print("🤰 Embryonic Saturation Status")
        print("=" * 60)
        print(f"  Saturation Level: {status['saturation_level']:.2%}")
        print(f"  Gestation Time: {status['gestation_hours']:.2f} часов")
        print(f"  Total Samples: {status['total_samples']}")
        print(f"  Total Surprise: {status['total_surprise']:.4f}")
        print(f"  Current Surprise: {status['current_surprise']:.4f}")
        print(f"  Avg Complexity: {status['avg_complexity']:.2f}")
        print(f"  Emotional Tone: {status['emotional_tone']}")
        print(f"  LR Multiplier: {status['lr_multiplier']:.2f}x")
        print(f"  Entropy Status: {status['entropy_status']}")
        print(f"  Ready for Birth: {status['ready_for_birth']}")
        print("=" * 60)

    def reset(self) -> None:
        """Сброс монитора (для новой гестации)."""
        self.entropy_history.clear()
        self.start_time = time.time()
        self.total_surprise = 0.0
        self.current_surprise = 0.0
        self.total_samples = 0
        self.avg_complexity = 0.5
        self.ready_for_birth = False
        self.current_emotional_tone = "neutral"
        self.current_lr_multiplier = 1.0

        if self.verbose:
            print("\n🔄 EmbryonicSaturation сброшен")
