"""
Эпизодический буфер памяти для Transformer слоев.

Хранит активации и градиенты Transformer слоев для последующей
консолидации во время "сна" модели.

Интеграция с DMNDreamGenerator для генерации "снов" в REM фазе.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Deque
from dataclasses import dataclass, field
from collections import deque
import numpy as np


@dataclass
class EpisodicEngram:
    """
    Эпизодическое воспоминание (аналог EpisodicEngram из оригинала).

    Attributes:
        tokens: Токены воспоминания.
        activations: Активации (keys, values, precision).
        fisher_importance: Важность по Fisher Information.
        surprise: Уровень "удивления" при сохранении.
        timestamp: Временная метка.
    """

    tokens: torch.Tensor  # Токены
    activations: Dict[str, torch.Tensor]  # keys, values, precision
    fisher_importance: torch.Tensor  # Fisher Information
    surprise: float  # Уровень удивления
    timestamp: int  # Временная метка

    def memory_size(self) -> int:
        """Размер памяти в байтах."""
        total = self.tokens.element_size() * self.tokens.numel()
        total += self.fisher_importance.element_size() * self.fisher_importance.numel()
        for tensor in self.activations.values():
            total += tensor.element_size() * tensor.numel()
        return total


@dataclass
class EpisodicMemory:
    """Эпизодическое воспоминание (расширенная версия)."""

    inputs: torch.Tensor  # Входные активации
    outputs: torch.Tensor  # Выходные активации
    attention_weights: Optional[torch.Tensor] = None  # Веса внимания
    layer_idx: int = 0  # Индекс слоя
    timestamp: int = 0  # Временная метка
    priority: float = 1.0  # Приоритет для реплея
    compressed: bool = False  # Сжато ли воспоминание
    fisher_importance: Optional[torch.Tensor] = None  # Fisher Information
    surprise: float = 0.0  # Уровень удивления
    precision: str = "8bit"  # Точность квантования
    tokens: Optional[List[int]] = None  # Оригинальные токены для CE loss

    def memory_size(self) -> int:
        """Размер памяти в байтах."""
        total = 0
        for tensor in [
            self.inputs,
            self.outputs,
            self.attention_weights,
            self.fisher_importance,
        ]:
            if tensor is not None:
                total += tensor.element_size() * tensor.numel()
        return total


@dataclass
class EpisodicBufferConfig:
    """Конфигурация эпизодического буфера."""

    max_capacity: int = 5000  # Максимальное количество воспоминаний
    max_memory_gb: float = 4.0  # Максимальный объем памяти в GB
    compression_ratio: float = 0.5  # Коэффициент сжатия
    priority_decay: float = 0.99  # Затухание приоритета
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    dtype: torch.dtype = field(default_factory=lambda: torch.float32)


class EpisodicBuffer:
    """
    Буфер эпизодической памяти для Transformer слоев.

    Особенности:
    - LRU eviction при заполнении
    - Приоритизация воспоминаний для реплея
    - Сжатие через PCA/квантование
    - Поддержка multi-layer хранения
    """

    def __init__(
        self,
        config: Optional[EpisodicBufferConfig] = None,
        verbose: bool = True,
    ) -> None:
        """
        Инициализация эпизодического буфера.

        Args:
            config: Конфигурация буфера.
            verbose: Выводить ли отладочную информацию.
        """
        self.config = config or EpisodicBufferConfig()
        self.verbose = verbose

        # Хранилище воспоминаний
        self.memories: Deque[EpisodicMemory] = deque(maxlen=self.config.max_capacity)
        self.layer_memories: Dict[int, Deque[EpisodicMemory]] = {}

        # Статистика
        self.total_added = 0
        self.total_evicted = 0
        self.total_compressed = 0

        # PCA компоненты для сжатия (ленивая инициализация)
        self.pca_components: Dict[int, torch.Tensor] = {}

    def store(
        self,
        inputs: torch.Tensor,
        outputs: torch.Tensor,
        layer_idx: int,
        attention_weights: Optional[torch.Tensor] = None,
        priority: float = 1.0,
        timestamp: Optional[int] = None,
        compress: bool = True,
        tokens: Optional[List[int]] = None,
    ) -> None:
        """
        Сохранение эпизодического воспоминания.

        Args:
            inputs: Входные активации.
            outputs: Выходные активации.
            layer_idx: Индекс слоя.
            attention_weights: Веса внимания (опционально).
            priority: Приоритет воспоминания.
            timestamp: Временная метка (по умолчанию текущий счетчик).
            compress: Сжимать ли данные при сохранении.
            tokens: Оригинальные токены (опционально, для CE loss).
        """
        if timestamp is None:
            timestamp = self.total_added

        # Детач от градиентного графа
        inputs = inputs.detach().to(self.config.device)
        outputs = outputs.detach().to(self.config.device)
        if attention_weights is not None:
            attention_weights = attention_weights.detach().to(self.config.device)

        # Сжатие через adaptive pooling и квантование
        if compress:
            inputs = self._compress_tensor(inputs)
            outputs = self._compress_tensor(outputs)
            if attention_weights is not None:
                attention_weights = self._compress_tensor(attention_weights)

        memory = EpisodicMemory(
            inputs=inputs,
            outputs=outputs,
            attention_weights=attention_weights,
            layer_idx=layer_idx,
            timestamp=timestamp,
            priority=priority,
            compressed=False,
            tokens=tokens,
        )

        # Проверка лимита памяти
        if (
            self._estimate_memory() + memory.memory_size()
            > self.config.max_memory_gb * 1024**3
        ):
            self._evict_low_priority()

        # Сохранение
        self.memories.append(memory)

        # Сохранение по слоям
        if layer_idx not in self.layer_memories:
            self.layer_memories[layer_idx] = deque()
        self.layer_memories[layer_idx].append(memory)

        self.total_added += 1

        if self.verbose and self.total_added % 100 == 0:
            print(
                f"EpisodicBuffer: сохранено {self.total_added} воспоминаний, "
                f"память: {self._estimate_memory() / 1024**2:.1f} MB"
            )

    def _compress_tensor(
        self,
        tensor: torch.Tensor,
        target_seq_len: Optional[int] = None,
        quantize_bits: int = 8,
    ) -> torch.Tensor:
        """
        Сжатие тензора через adaptive pooling и квантование.

        Args:
            tensor: Тензор для сжатия.
            target_seq_len: Целевая длина последовательности (или None для auto).
            quantize_bits: Количество бит для квантования (4 или 8).

        Returns:
            torch.Tensor: Сжатый тензор.
        """
        if tensor.dim() < 2:
            return tensor

        # Adaptive pooling для уменьшения sequence length
        if tensor.dim() == 3:
            # (batch, seq_len, hidden)
            batch_size, seq_len, hidden_size = tensor.shape

            # Целевая длина последовательности
            if target_seq_len is None:
                target_seq_len = max(1, int(seq_len * self.config.compression_ratio))

            if seq_len > target_seq_len:
                # Transpose для pooling по последовательности
                tensor = tensor.transpose(1, 2)  # (batch, hidden, seq_len)

                # Adaptive average pooling
                tensor = torch.nn.functional.adaptive_avg_pool1d(tensor, target_seq_len)

                tensor = tensor.transpose(1, 2)  # (batch, seq_len, hidden)

        elif tensor.dim() == 2:
            # (seq_len, hidden)
            seq_len, hidden_size = tensor.shape

            if target_seq_len is None:
                target_seq_len = max(1, int(seq_len * self.config.compression_ratio))

            if seq_len > target_seq_len:
                tensor = tensor.unsqueeze(0).transpose(1, 2)  # (1, hidden, seq_len)
                tensor = torch.nn.functional.adaptive_avg_pool1d(tensor, target_seq_len)
                tensor = tensor.transpose(1, 2).squeeze(0)  # (target_seq_len, hidden)

        # Квантование
        tensor = self._quantize(tensor, bits=quantize_bits)

        return tensor

    def _quantize(
        self,
        tensor: torch.Tensor,
        bits: int = 8,
    ) -> torch.Tensor:
        """
        Квантование тензора до указанного количества бит.

        Args:
            tensor: Тензор для квантования.
            bits: Количество бит (4 или 8).

        Returns:
            torch.Tensor: Квантованный тензор.
        """
        if bits >= 32:
            return tensor

        # Определение количества уровней квантования
        levels = 2**bits

        # Минимум и максимум для нормализации
        min_val = tensor.min()
        max_val = tensor.max()

        # Если диапазон слишком мал, возвращаем оригинал
        if max_val - min_val < 1e-8:
            return tensor

        # Нормализация к [0, levels-1]
        normalized = (tensor - min_val) / (max_val - min_val) * (levels - 1)

        # Округление и квантование
        quantized_int = normalized.round().clamp(0, levels - 1)

        # Де-квантование обратно к исходному диапазону
        dequantized = quantized_int / (levels - 1) * (max_val - min_val) + min_val

        return dequantized

    def sample(
        self,
        batch_size: int,
        layer_idx: Optional[int] = None,
        priority_sampling: bool = True,
    ) -> List[EpisodicMemory]:
        """
        Выборка воспоминаний для реплея.

        Args:
            batch_size: Размер выборки.
            layer_idx: Индекс слоя (или None для всех).
            priority_sampling: Использовать ли приоритетную выборку.

        Returns:
            List[EpisodicMemory]: Выбранные воспоминания.
        """
        if layer_idx is not None:
            available = list(self.layer_memories.get(layer_idx, []))
        else:
            available = list(self.memories)

        if not available:
            return []

        if priority_sampling and len(available) > batch_size:
            # Приоритетная выборка
            priorities = torch.tensor([m.priority for m in available])
            probs = torch.softmax(priorities, dim=0)
            indices = torch.multinomial(probs, batch_size, replacement=False)
            return [available[i] for i in indices]
        else:
            # Случайная выборка
            indices = torch.randperm(len(available))[:batch_size]
            return [available[i] for i in indices]

    def compress(
        self,
        layer_idx: Optional[int] = None,
        method: str = "pca",
    ) -> int:
        """
        Сжатие воспоминаний.

        Args:
            layer_idx: Индекс слоя (или None для всех).
            method: Метод сжатия ("pca", "quantize").

        Returns:
            int: Количество сжатых воспоминаний.
        """
        compressed_count = 0

        memories_to_compress = (
            list(self.layer_memories.get(layer_idx, []))
            if layer_idx is not None
            else list(self.memories)
        )

        for memory in memories_to_compress:
            if memory.compressed:
                continue

            if method == "pca":
                self._compress_pca(memory)
            elif method == "quantize":
                self._compress_quantize(memory)

            memory.compressed = True
            compressed_count += 1
            self.total_compressed += 1

        if self.verbose:
            print(f"Сжато {compressed_count} воспоминаний (метод: {method})")

        return compressed_count

    def _compress_pca(self, memory: EpisodicMemory) -> None:
        """
        PCA сжатие активаций.

        Args:
            memory: Воспоминание для сжатия.
        """
        # Упрощенная PCA через SVD
        inputs_flat = memory.inputs.view(-1, memory.inputs.shape[-1])

        if inputs_flat.shape[0] < inputs_flat.shape[1]:
            # Недостаточно данных для PCA
            return

        # Вычисление главных компонент
        U, S, Vh = torch.linalg.svd(inputs_flat, full_matrices=False)

        # Сохранение компонент
        n_components = max(1, int(inputs_flat.shape[1] * self.config.compression_ratio))
        self.pca_components[memory.layer_idx] = Vh[:n_components]

        # Проекция и реконструкция (для экономии места)
        # В реальной реализации здесь было бы сжатие
        # Для простоты просто помечаем как сжатое

    def _compress_quantize(self, memory: EpisodicMemory) -> None:
        """
        Квантование активаций.

        Args:
            memory: Воспоминание для сжатия.
        """

        # Квантование до 8 бит
        def quantize_tensor(tensor: torch.Tensor) -> torch.Tensor:
            min_val = tensor.min()
            max_val = tensor.max()
            if max_val - min_val < 1e-8:
                return tensor
            normalized = (tensor - min_val) / (max_val - min_val)
            quantized = (normalized * 255).round().to(torch.uint8)
            return quantized

        memory.inputs = quantize_tensor(memory.inputs)
        memory.outputs = quantize_tensor(memory.outputs)
        if memory.attention_weights is not None:
            memory.attention_weights = quantize_tensor(memory.attention_weights)

    def _evict_low_priority(self) -> None:
        """Удаление воспоминаний с наименьшим приоритетом."""
        if not self.memories:
            return

        # Сортировка по приоритету
        sorted_memories = sorted(self.memories, key=lambda m: m.priority)

        # Удаление 10% с наименьшим приоритетом
        num_to_evict = max(1, len(sorted_memories) // 10)

        for _ in range(num_to_evict):
            if self.memories:
                evicted = self.memories.popleft()
                self.total_evicted += 1

                # Удаление из layer_memories
                if evicted.layer_idx in self.layer_memories:
                    layer_deque = self.layer_memories[evicted.layer_idx]
                    try:
                        layer_deque.remove(evicted)
                    except ValueError:
                        pass

    def _estimate_memory(self) -> int:
        """
        Оценка используемой памяти.

        Returns:
            int: Объем памяти в байтах.
        """
        total = 0
        for memory in self.memories:
            total += memory.memory_size()
        return total

    def decay_priorities(self) -> None:
        """Затухание приоритетов всех воспоминаний."""
        for memory in self.memories:
            memory.priority *= self.config.priority_decay

    def clear(self) -> None:
        """Очистка буфера."""
        self.memories.clear()
        self.layer_memories.clear()
        self.pca_components.clear()

        if self.verbose:
            print("EpisodicBuffer: очищено")

    def get_statistics(self) -> Dict[str, Any]:
        """
        Получение статистики буфера.

        Returns:
            Dict[str, Any]: Статистика.
        """
        return {
            "total_memories": len(self.memories),
            "total_added": self.total_added,
            "total_evicted": self.total_evicted,
            "total_compressed": self.total_compressed,
            "memory_mb": self._estimate_memory() / 1024**2,
            "layers": list(self.layer_memories.keys()),
            "pca_components": len(self.pca_components),
        }

    def save(self, path: str) -> int:
        """
        Сохранение буфера на диск.

        Args:
            path: Путь для сохранения (.pt).

        Returns:
            int: Количество сохранённых воспоминаний.
        """
        memories_data = []
        for mem in self.memories:
            memories_data.append(
                {
                    "inputs": mem.inputs.cpu(),
                    "outputs": mem.outputs.cpu(),
                    "layer_idx": mem.layer_idx,
                    "timestamp": mem.timestamp,
                    "priority": mem.priority,
                    "compressed": mem.compressed,
                    "surprise": mem.surprise,
                }
            )

        state = {
            "memories": memories_data,
            "total_added": self.total_added,
            "total_evicted": self.total_evicted,
            "total_compressed": self.total_compressed,
            "config": {
                "max_capacity": self.config.max_capacity,
                "max_memory_gb": self.config.max_memory_gb,
                "compression_ratio": self.config.compression_ratio,
            },
        }

        torch.save(state, path)

        if self.verbose:
            print(
                f"EpisodicBuffer: сохранено {len(memories_data)} воспоминаний в {path}"
            )

        return len(memories_data)

    def load(self, path: str) -> int:
        """
        Загрузка буфера с диска.

        Args:
            path: Путь к файлу (.pt).

        Returns:
            int: Количество загруженных воспоминаний.
        """
        if not Path(path).exists():
            return 0

        state = torch.load(path, map_location=self.config.device, weights_only=True)

        memories_data = state.get("memories", [])
        for mem_data in memories_data:
            memory = EpisodicMemory(
                inputs=mem_data["inputs"],
                outputs=mem_data["outputs"],
                layer_idx=mem_data["layer_idx"],
                timestamp=mem_data["timestamp"],
                priority=mem_data["priority"],
                compressed=mem_data["compressed"],
                surprise=mem_data.get("surprise", 0.0),
            )
            self.memories.append(memory)

            if memory.layer_idx not in self.layer_memories:
                self.layer_memories[memory.layer_idx] = deque()
            self.layer_memories[memory.layer_idx].append(memory)

        self.total_added = state.get("total_added", 0)
        self.total_evicted = state.get("total_evicted", 0)
        self.total_compressed = state.get("total_compressed", 0)

        if self.verbose:
            print(
                f"EpisodicBuffer: загружено {len(memories_data)} воспоминаний из {path}"
            )

        return len(memories_data)

    def print_summary(self) -> None:
        """Вывод сводки о буфере."""
        stats = self.get_statistics()

        print("\n" + "=" * 60)
        print("EpisodicBuffer Summary")
        print("=" * 60)
        print(f"Total memories: {stats['total_memories']}")
        print(f"Total added: {stats['total_added']}")
        print(f"Total evicted: {stats['total_evicted']}")
        print(f"Total compressed: {stats['total_compressed']}")
        print(f"Memory usage: {stats['memory_mb']:.2f} MB")
        print(f"Layers: {stats['layers']}")
        print(f"Compression ratio: {self.config.compression_ratio}")
        print("=" * 60 + "\n")

    def clear(self, keep_top_k: int = 0) -> int:
        """Очистить буфер после консолидации.
        
        Args:
            keep_top_k: Сколько лучших воспоминаний оставить (0 = очистить всё)
        
        Returns:
            Количество удалённых воспоминаний
        """
        total = len(self.memories)
        removed = total - keep_top_k
        
        if keep_top_k > 0:
            # Оставить только top-k по приоритету
            sorted_memories = sorted(
                self.memories, 
                key=lambda m: m.priority, 
                reverse=True
            )
            to_keep = sorted_memories[:keep_top_k]
            self.memories = deque(to_keep, maxlen=self.config.max_capacity)
            
            # Пересоздать layer_memories
            self.layer_memories = {}
            for m in to_keep:
                if m.layer_idx not in self.layer_memories:
                    self.layer_memories[m.layer_idx] = deque()
                self.layer_memories[m.layer_idx].append(m)
        else:
            self.memories.clear()
            self.layer_memories.clear()
        
        if self.verbose:
            print(f"EpisodicBuffer: очищено {removed} воспоминаний, оставлено {keep_top_k}")
        
        return removed


class ReplayBuffer(EpisodicBuffer):
    """
    Буфер для реплея воспоминаний во время "сна".

    Расширяет EpisodicBuffer функциями для консолидации.
    """

    def __init__(
        self,
        config: Optional[EpisodicBufferConfig] = None,
        replay_batch_size: int = 32,
        verbose: bool = True,
    ) -> None:
        """
        Инициализация replay буфера.

        Args:
            config: Конфигурация буфера.
            replay_batch_size: Размер батча для реплея.
            verbose: Выводить ли отладочную информацию.
        """
        super().__init__(config, verbose)
        self.replay_batch_size = replay_batch_size
        self.replay_count = 0

    def prepare_replay_batch(
        self,
        layer_idx: int,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """
        Подготовка батча для реплея.

        Args:
            layer_idx: Индекс слоя.

        Returns:
            Optional[Dict[str, torch.Tensor]]: Батч данных или None.
        """
        memories = self.sample(self.replay_batch_size, layer_idx=layer_idx)

        if not memories:
            return None

        # Стакирование данных
        inputs = torch.stack([m.inputs for m in memories])
        outputs = torch.stack([m.outputs for m in memories])

        attention_weights = None
        if memories[0].attention_weights is not None:
            attention_weights = torch.stack([m.attention_weights for m in memories])

        self.replay_count += 1

        return {
            "inputs": inputs,
            "outputs": outputs,
            "attention_weights": attention_weights,
            "layer_idx": layer_idx,
        }

    def get_replay_statistics(self) -> Dict[str, Any]:
        """
        Получение статистики реплея.

        Returns:
            Dict[str, Any]: Статистика.
        """
        stats = self.get_statistics()
        stats["replay_count"] = self.replay_count
        stats["replay_batch_size"] = self.replay_batch_size
        return stats
