"""
Утилиты для автоматического определения и распределения GPU.

Поддержка конфигураций:
- NVIDIA V100 (fp16)
- NVIDIA RTX 3060 (bf16)
- NVIDIA RTX 5090 (bf16)
- Мульти-GPU конфигурации
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum

import torch


class GPUType(Enum):
    """Типы поддерживаемых GPU."""

    V100 = "v100"
    RTX3060 = "rtx3060"
    RTX5090 = "rtx5090"
    A100 = "a100"
    H100 = "h100"
    UNKNOWN = "unknown"


@dataclass
class GPUInfo:
    """Информация о GPU."""

    name: str
    type: GPUType
    index: int
    memory_total: int  # В байтах
    memory_free: int  # В байтах
    compute_capability: Tuple[int, int]
    supports_bf16: bool
    supports_fp16: bool

    def get_recommended_dtype(self) -> str:
        """Рекомендуемый тип данных для GPU."""
        if self.supports_bf16:
            return "bf16"
        elif self.supports_fp16:
            return "fp16"
        else:
            return "fp32"


@dataclass
class DeviceManager:
    """
    Менеджер устройств для автоматического распределения модели.

    Автоматически определяет доступные GPU и их характеристики,
    рекомендует оптимальное распределение слоев модели.
    """

    gpus: List[GPUInfo] = field(default_factory=list)
    cpu_offload: bool = False
    verbose: bool = True

    def __post_init__(self) -> None:
        """Инициализация после создания."""
        if not self.gpus:
            self._detect_gpus()

    def _detect_gpus(self) -> None:
        """Обнаружение доступных GPU."""
        if not torch.cuda.is_available():
            if self.verbose:
                print("CUDA недоступна, используем CPU")
            return

        num_gpus = torch.cuda.device_count()
        if self.verbose:
            print(f"Обнаружено GPU: {num_gpus}")

        for i in range(num_gpus):
            props = torch.cuda.get_device_properties(i)
            gpu_info = self._parse_gpu_properties(i, props)
            self.gpus.append(gpu_info)

            if self.verbose:
                print(
                    f"  GPU {i}: {gpu_info.name} ({gpu_info.type.value}), "
                    f"{gpu_info.memory_total / 1024**3:.1f} GB, "
                    f"dtype: {gpu_info.get_recommended_dtype()}"
                )

    def _parse_gpu_properties(self, index: int, props: Any) -> GPUInfo:
        """
        Парсинг свойств GPU.

        Args:
            index: Индекс GPU.
            props: Объект свойств torch.cuda.

        Returns:
            GPUInfo: Информация о GPU.
        """
        name = props.name.lower()

        # Определение типа GPU
        if "v100" in name:
            gpu_type = GPUType.V100
        elif "3060" in name:
            gpu_type = GPUType.RTX3060
        elif "5090" in name or "rtx 50" in name:
            gpu_type = GPUType.RTX5090
        elif "a100" in name:
            gpu_type = GPUType.A100
        elif "h100" in name:
            gpu_type = GPUType.H100
        else:
            gpu_type = GPUType.UNKNOWN

        # Определение поддержки типов данных
        # bf16 поддерживается начиная с Ampere (SM 8.0)
        major, minor = props.major, props.minor
        supports_bf16 = major >= 8
        supports_fp16 = major >= 6  # Volta и новее

        # Получение информации о памяти
        memory_total = props.total_memory
        try:
            memory_free = torch.cuda.mem_get_info(index)[0]
        except Exception:
            memory_free = memory_total

        return GPUInfo(
            name=props.name,
            type=gpu_type,
            index=index,
            memory_total=memory_total,
            memory_free=memory_free,
            compute_capability=(major, minor),
            supports_bf16=supports_bf16,
            supports_fp16=supports_fp16,
        )

    def get_optimal_dtype(self) -> str:
        """
        Получение оптимального типа данных для доступных GPU.

        Returns:
            str: Рекомендуемый тип данных ('bf16', 'fp16', 'fp32').
        """
        if not self.gpus:
            return "fp32"

        # Приоритет: bf16 > fp16 > fp32
        for gpu in self.gpus:
            if gpu.supports_bf16:
                return "bf16"

        for gpu in self.gpus:
            if gpu.supports_fp16:
                return "fp16"

        return "fp32"

    def create_device_map(
        self,
        num_layers: int,
        model_memory_gb: float,
        reserve_memory_gb: float = 1.0,
        prefer_gpu0: bool = True,
    ) -> Dict[str, str]:
        if not self.gpus:
            return {}

        device_map = {}

        if prefer_gpu0 and len(self.gpus) > 0:
            sorted_gpus = sorted(
                self.gpus, key=lambda g: (g.index != 0, -g.memory_free)
            )
        else:
            sorted_gpus = sorted(self.gpus, key=lambda g: -g.memory_free)

        first_gpu = sorted_gpus[0]
        first_gpu_memory_gb = first_gpu.memory_free / 1024**3 - reserve_memory_gb

        if first_gpu_memory_gb >= model_memory_gb:
            for layer_idx in range(num_layers):
                device_map[f"model.layers.{layer_idx}"] = f"cuda:{first_gpu.index}"
            device_map["model.embed_tokens"] = f"cuda:{first_gpu.index}"
            device_map["lm_head"] = f"cuda:{first_gpu.index}"
            return device_map

        layer_idx = 0
        for gpu in sorted_gpus:
            gpu_memory_gb = gpu.memory_free / 1024**3 - reserve_memory_gb
            if gpu_memory_gb <= 0:
                continue

            layers_on_gpu = int(gpu_memory_gb / (model_memory_gb / num_layers))
            layers_on_gpu = max(1, layers_on_gpu)

            for _ in range(layers_on_gpu):
                if layer_idx < num_layers:
                    device_map[f"model.layers.{layer_idx}"] = f"cuda:{gpu.index}"
                    layer_idx += 1

        while layer_idx < num_layers:
            device_map[f"model.layers.{layer_idx}"] = "cpu"
            layer_idx += 1

        device_map["model.embed_tokens"] = f"cuda:{sorted_gpus[0].index}"
        device_map["lm_head"] = f"cuda:{sorted_gpus[0].index}"

        return device_map

    def get_gpu_for_layer(
        self,
        layer_idx: int,
        num_layers: int,
        transformer_layers: Optional[List[int]] = None,
    ) -> str:
        """
        Получение устройства для конкретного слоя.

        Args:
            layer_idx: Индекс слоя.
            num_layers: Общее количество слоев.
            transformer_layers: Индексы Transformer слоев.

        Returns:
            str: Устройство для слоя.
        """
        if not self.gpus:
            return "cpu"

        # Приоритет: Transformer слои на GPU с поддержкой bf16
        if transformer_layers and layer_idx in transformer_layers:
            # Transformer слои на GPU с поддержкой bf16
            bf16_gpus = [g for g in self.gpus if g.supports_bf16]
            if bf16_gpus:
                return f"cuda:{bf16_gpus[0].index}"

        # Распределение по умолчанию
        gpu_index = layer_idx % len(self.gpus)
        return f"cuda:{self.gpus[gpu_index].index}"

    def print_summary(self) -> None:
        """Вывод сводки о доступных устройствах."""
        print("\n" + "=" * 60)
        print("Device Manager Summary")
        print("=" * 60)

        if not self.gpus:
            print("GPU не обнаружены, используем CPU")
            print("=" * 60 + "\n")
            return

        print(f"Доступно GPU: {len(self.gpus)}")
        print()

        for gpu in self.gpus:
            print(f"GPU {gpu.index}:")
            print(f"  Name: {gpu.name}")
            print(f"  Type: {gpu.type.value}")
            print(
                f"  Memory: {gpu.memory_free / 1024**2:.0f} MB free / "
                f"{gpu.memory_total / 1024**2:.0f} MB total"
            )
            print(f"  Compute: {gpu.compute_capability[0]}.{gpu.compute_capability[1]}")
            print(f"  BF16: {'✓' if gpu.supports_bf16 else '✗'}")
            print(f"  FP16: {'✓' if gpu.supports_fp16 else '✗'}")
            print(f"  Recommended dtype: {gpu.get_recommended_dtype()}")
            print()

        print(f"Optimal dtype для системы: {self.get_optimal_dtype()}")
        print("=" * 60 + "\n")


def get_device_manager(verbose: bool = True) -> DeviceManager:
    """
    Создание менеджера устройств.

    Args:
        verbose: Выводить ли информацию об обнаруженных устройствах.

    Returns:
        DeviceManager: Менеджер устройств.
    """
    return DeviceManager(verbose=verbose)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """
    Простая функция для автоопределения устройства.

    Args:
        prefer_cuda: Предпочитать ли CUDA.

    Returns:
        torch.device: Устройство (cuda или cpu).
    """
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def auto_configure_dtype() -> str:
    manager = get_device_manager(verbose=False)
    return manager.get_optimal_dtype()


def create_optimal_device_map(
    num_layers: int,
    model_memory_gb: float,
    reserve_memory_gb: float = 1.0,
) -> Dict[str, str]:
    manager = get_device_manager(verbose=False)
    return manager.create_device_map(
        num_layers=num_layers,
        model_memory_gb=model_memory_gb,
        reserve_memory_gb=reserve_memory_gb,
        prefer_gpu0=True,
    )
