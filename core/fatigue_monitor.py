"""
Fatigue Monitor с Manifold-Aware Gradient Accumulation.

Отслеживает усталость модели и накапливает градиенты геометрически корректно
на римановом многообразии параметров.
"""

import time
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import numpy as np

import torch
import torch.nn.functional as F

from .manifold_accumulator import ManifoldAwareAccumulator, SleepPressure


logger = logging.getLogger(__name__)


@dataclass
class FatigueConfig:
    """Конфигурация мониторинга усталости."""
    
    # Пороги
    fatigue_threshold: float = 0.7
    critical_fatigue_threshold: float = 0.9
    recovery_threshold: float = 0.3
    
    # Параметры накопления
    fatigue_rate: float = 0.001
    cognitive_load_rate: float = 0.01
    decay_rate: float = 0.0005
    
    # Окна мониторинга
    window_size: int = 100
    efficiency_window: int = 50
    
    # Параметры восстановления
    sleep_recovery_rate: float = 0.1
    micro_rest_rate: float = 0.01
    
    # Manifold параметры
    manifold_max_history: int = 1000
    fisher_sample_ratio: float = 0.3


@dataclass
class FatigueMetrics:
    """Метрики усталости."""
    
    # Текущие значения
    fatigue_level: float = 0.0
    cognitive_load: float = 0.0
    processing_efficiency: float = 1.0
    sleep_pressure: float = 0.0
    
    # Статистика
    total_tokens_processed: int = 0
    total_forward_passes: int = 0
    total_sleep_cycles: int = 0
    
    # Временные метки
    last_update_time: float = field(default_factory=time.time)
    last_sleep_time: float = 0.0
    total_awake_time: float = 0.0
    
    # История
    fatigue_history: List[float] = field(default_factory=list)
    efficiency_history: List[float] = field(default_factory=list)


class FatigueMonitor:
    """
    Монитор гомеостатического состояния с Manifold-Aware накоплением.
    
    Особенности:
    - Накопление surprise-based adenosine
    - Manifold-aware gradient accumulation
    - Natural Gradient computation
    - Auto-detect device (CPU/CUDA)
    """
    
    def __init__(
        self,
        config: Optional[FatigueConfig] = None,
        device: Optional[torch.device] = None,
        verbose: bool = True,
    ) -> None:
        """
        Инициализация Fatigue Monitor.
        
        Args:
            config: Конфигурация.
            device: Устройство (None = auto-detect).
            verbose: Выводить ли информацию.
        """
        self.config = config or FatigueConfig()
        self.verbose = verbose
        
        # Auto-detect device
        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = device
        
        self.metrics = FatigueMetrics()
        
        # Буферы для истории
        self.buffer_size = self.config.window_size
        self.loss_history = torch.zeros(self.buffer_size, device=self.device)
        self.grad_norm_history = torch.zeros(self.buffer_size, device=self.device)
        self.entropy_history = torch.zeros(self.buffer_size, device=self.device)
        self.ptr = 0
        
        # Adenosine accumulator
        self.adenosine_accumulator = torch.tensor(0.0, device=self.device)
        self.expected_loss = torch.tensor(0.0, device=self.device)
        
        # Manifold-aware accumulator
        self.manifold_accumulator = ManifoldAwareAccumulator(
            max_history=self.config.manifold_max_history,
            device=self.device,
        )
    
    def update(
        self,
        loss: torch.Tensor,
        grad_norm: torch.Tensor,
        logits: torch.Tensor,
        params: Optional[Dict[str, torch.Tensor]] = None,
        gradients: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """
        Обновление метрик усталости.
        
        Args:
            loss: Текущий loss.
            grad_norm: Норма градиента.
            logits: Логиты модели.
            params: Параметры модели (для manifold accumulation).
            gradients: Градиенты (для manifold accumulation).
        """
        with torch.no_grad():
            # Перенос на устройство
            loss = loss.to(self.device) if torch.is_tensor(loss) else torch.tensor(loss, device=self.device)
            grad_norm = grad_norm.to(self.device) if torch.is_tensor(grad_norm) else torch.tensor(grad_norm, device=self.device)
            logits = logits.to(self.device)
            
            # Surprise-based adenosine накопление
            surprise = torch.abs(loss - self.expected_loss)
            self.adenosine_accumulator += 0.1 * surprise
            self.adenosine_accumulator.clamp_(0.0, 10.0)
            
            # Update expected loss (exponential moving average)
            self.expected_loss = 0.9 * self.expected_loss + 0.1 * loss
            
            # Вычисление энтропии предсказаний
            probs = F.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
            
            # Запись в буфер
            idx = self.ptr % self.buffer_size
            self.loss_history[idx] = loss
            self.grad_norm_history[idx] = grad_norm
            self.entropy_history[idx] = entropy
            self.ptr += 1
            
            # Manifold-aware gradient accumulation
            if params is not None and gradients is not None:
                params = {k: v.to(self.device) for k, v in params.items()}
                gradients = {k: v.to(self.device) for k, v in gradients.items()}
                
                # Fisher Information диагональ
                fisher = {k: g.pow(2) for k, g in gradients.items()}
                
                self.manifold_accumulator.accumulate(
                    params, gradients, fisher
                )
    
    def on_forward_pass(
        self,
        num_tokens: int,
        sequence_length: int,
        latency_ms: Optional[float] = None,
        loss: Optional[torch.Tensor] = None,
        logits: Optional[torch.Tensor] = None,
        params: Optional[Dict[str, torch.Tensor]] = None,
        gradients: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """
        Обработка прямого прохода модели.
        
        Args:
            num_tokens: Количество токенов.
            sequence_length: Длина последовательности.
            latency_ms: Задержка в мс.
            loss: Loss тензор.
            logits: Логиты.
            params: Параметры.
            gradients: Градиенты.
        """
        current_time = time.time()
        
        # Обновление метрик
        self.metrics.total_tokens_processed += num_tokens
        self.metrics.total_forward_passes += 1
        
        # Накопление усталости
        token_fatigue = num_tokens * self.config.fatigue_rate
        length_fatigue = sequence_length * self.config.fatigue_rate * 0.1
        
        self.metrics.fatigue_level = min(
            1.0,
            self.metrics.fatigue_level + token_fatigue + length_fatigue
        )
        
        # Когнитивная нагрузка
        complexity_factor = sequence_length / self.config.window_size
        self.metrics.cognitive_load = min(
            1.0,
            self.metrics.cognitive_load + complexity_factor * self.config.cognitive_load_rate
        )
        
        # Обновление fatigue monitor с градиентами
        if loss is not None and logits is not None:
            grad_norm = torch.tensor(0.01, device=self.device)  # Заглушка
            self.update(
                loss=loss,
                grad_norm=grad_norm,
                logits=logits,
                params=params,
                gradients=gradients,
            )
        
        # Эффективность
        self._update_efficiency(latency_ms)
        
        # Давление сна
        self._update_sleep_pressure()
        
        # Естественный спад
        self._apply_decay(current_time)
        
        # Временные метки
        self.metrics.last_update_time = current_time
        
        # История
        self.metrics.fatigue_history.append(self.metrics.fatigue_level)
        self.metrics.efficiency_history.append(self.metrics.processing_efficiency)
    
    def _update_efficiency(self, latency_ms: Optional[float]) -> None:
        """Обновление эффективности обработки."""
        if latency_ms is not None:
            self._latency_queue = getattr(self, '_latency_queue', [])
            self._latency_queue.append(latency_ms)
            
            if len(self._latency_queue) > 1:
                avg_latency = np.mean(self._latency_queue[-self.config.efficiency_window:])
                baseline_latency = 10.0
                efficiency = baseline_latency / (baseline_latency + avg_latency)
                self.metrics.processing_efficiency = max(0.0, min(1.0, efficiency))
    
    def _update_sleep_pressure(self) -> None:
        """Обновление давления сна."""
        fatigue_component = self.metrics.fatigue_level * 0.6
        load_component = self.metrics.cognitive_load * 0.4
        self.metrics.sleep_pressure = min(1.0, fatigue_component + load_component)
    
    def _apply_decay(self, current_time: float) -> None:
        """Естественный спад усталости."""
        time_delta = current_time - self.metrics.last_update_time
        
        if time_delta > 0:
            decay = time_delta * self.config.decay_rate
            self.metrics.fatigue_level = max(0.0, self.metrics.fatigue_level - decay)
            self.metrics.cognitive_load = max(0.0, self.metrics.cognitive_load - decay)
    
    def get_pressure(self) -> SleepPressure:
        """
        Получение текущего давления сна.
        
        Returns:
            SleepPressure: Давление сна.
        """
        with torch.no_grad():
            recent_entropy = (
                self.entropy_history[:min(self.ptr, self.buffer_size)].mean().item()
                if self.ptr > 0 else 0.0
            )
            
            return SleepPressure(
                adenosine_level=self.adenosine_accumulator.item(),
                cortical_entropy=recent_entropy,
                metabolic_debt=0.0,
                manifold_curvature=0.0,
                circadian_phase=0.0,
            )
    
    def get_natural_gradient(self) -> Dict[str, torch.Tensor]:
        """
        Получение Natural Gradient.
        
        Returns:
            Dict[str, torch.Tensor]: Natural Gradient.
        """
        return self.manifold_accumulator.compute_natural_gradient()
    
    def reset_after_sleep(self, sleep_quality: float) -> None:
        """
        Сброс после сна.
        
        Args:
            sleep_quality: Качество сна (0-1).
        """
        with torch.no_grad():
            # Сброс adenosine
            self.adenosine_accumulator *= (1.0 - sleep_quality)
            
            # Сброс manifold accumulator
            self.manifold_accumulator.reset()
        
        self.metrics.fatigue_level = max(0.0, self.metrics.fatigue_level * (1.0 - sleep_quality))
        self.metrics.cognitive_load = max(0.0, self.metrics.cognitive_load * (1.0 - sleep_quality))
    
    def should_sleep(self, threshold: Optional[float] = None) -> bool:
        """
        Проверка необходимости сна.
        
        Args:
            threshold: Порог (по умолчанию config.fatigue_threshold).
            
        Returns:
            bool: True если нужно спать.
        """
        if threshold is None:
            threshold = self.config.fatigue_threshold
        
        pressure = self.get_pressure()
        return pressure.total_pressure > threshold
    
    def get_fatigue_level(self) -> float:
        """Уровень усталости."""
        return self.metrics.fatigue_level
    
    def get_cognitive_load(self) -> float:
        """Когнитивная нагрузка."""
        return self.metrics.cognitive_load
    
    def get_processing_efficiency(self) -> float:
        """Эффективность обработки."""
        return self.metrics.processing_efficiency
    
    def get_sleep_pressure(self) -> float:
        """Давление сна."""
        return self.get_pressure().total_pressure
    
    def get_metrics(self) -> Dict[str, Any]:
        """Все метрики."""
        return {
            "fatigue_level": self.metrics.fatigue_level,
            "cognitive_load": self.metrics.cognitive_load,
            "processing_efficiency": self.metrics.processing_efficiency,
            "sleep_pressure": self.get_sleep_pressure(),
            "total_tokens_processed": self.metrics.total_tokens_processed,
            "total_forward_passes": self.metrics.total_forward_passes,
            "total_sleep_cycles": self.metrics.total_sleep_cycles,
            "manifold_distance": self.manifold_accumulator.get_manifold_distance(),
            "manifold_history_size": len(self.manifold_accumulator.tangent_vectors),
        }
    
    def reset(self) -> None:
        """Полный сброс."""
        self.metrics = FatigueMetrics()
        self.adenosine_accumulator.zero_()
        self.expected_loss.zero_()
        self.manifold_accumulator.reset()
        
        if self.verbose:
            print("Fatigue Monitor сброшен")
    
    def print_summary(self) -> None:
        """Вывод сводки."""
        metrics = self.get_metrics()
        
        print("\n" + "=" * 60)
        print("Fatigue Monitor Summary")
        print("=" * 60)
        print(f"Fatigue level: {metrics['fatigue_level']:.3f}")
        print(f"Cognitive load: {metrics['cognitive_load']:.3f}")
        print(f"Processing efficiency: {metrics['processing_efficiency']:.3f}")
        print(f"Sleep pressure: {metrics['sleep_pressure']:.3f}")
        print()
        print(f"Total tokens: {metrics['total_tokens_processed']:,}")
        print(f"Total forward passes: {metrics['total_forward_passes']:,}")
        print(f"Sleep cycles: {metrics['total_sleep_cycles']}")
        print()
        print(f"Manifold distance: {metrics['manifold_distance']:.4f}")
        print(f"Manifold history: {metrics['manifold_history_size']}")
        print("=" * 60 + "\n")
    
    def get_status(self) -> str:
        """Текстовый статус."""
        fatigue = self.metrics.fatigue_level
        
        if fatigue >= self.config.critical_fatigue_threshold:
            return "CRITICAL - требуется немедленный сон"
        elif fatigue >= self.config.fatigue_threshold:
            return "TIRED - рекомендуется сон"
        elif fatigue >= self.config.recovery_threshold:
            return "FATIGUED - накоплена усталость"
        else:
            return "READY - модель готова к работе"
