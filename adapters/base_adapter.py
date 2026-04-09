"""
Базовый класс адаптера для SomnolentLLM.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

import torch
import torch.nn as nn


class LoRAInitMethod(str, Enum):
    """Методы инициализации LoRA весов."""

    ZERO = "zero"  # Нулевая инициализация (по умолчанию)
    SVD = "svd"  # SVD разложение базовых весов
    PARENT = "parent"  # Инициализация от родительской модели
    ORTHOGONAL = "orthogonal"  # Ортогональная инициализация
    KAIMING = "kaiming"  # Kaiming uniform (существующая)


@dataclass
class AdapterConfig:
    r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.1
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    init_method: str = "zero"

    def scaling(self) -> float:
        return self.lora_alpha / self.r


class BaseAdapter(ABC):
    """
    Базовый класс адаптера для fine-tuning модели.

    Предоставляет интерфейс для применения адаптеров (LoRA, etc.)
    к определенным слоям модели.
    """

    def __init__(
        self,
        config: AdapterConfig,
        model: Optional[nn.Module] = None,
        verbose: bool = True,
    ) -> None:
        """
        Инициализация адаптера.

        Args:
            config: Конфигурация адаптера.
            model: Модель для применения адаптера.
            verbose: Выводить ли отладочную информацию.
        """
        self.config = config
        self.model = model
        self.verbose = verbose
        self.active_adapters: Dict[str, nn.Module] = {}
        self.frozen_modules: List[str] = []

    @abstractmethod
    def apply_adapter(self, module: nn.Module, module_name: str) -> nn.Module:
        """
        Применение адаптера к модулю.

        Args:
            module: Модуль для адаптации.
            module_name: Имя модуля.

        Returns:
            nn.Module: Адаптированный модуль.
        """
        pass

    @abstractmethod
    def get_trainable_layers(self) -> List[str]:
        """
        Получение списка обучаемых слоев.

        Returns:
            List[str]: Имена обучаемых слоев.
        """
        pass

    def freeze_model(self) -> None:
        """Заморозка всех параметров модели."""
        if self.model is None:
            return

        for name, param in self.model.named_parameters():
            param.requires_grad = False
            self.frozen_modules.append(name)

        if self.verbose:
            print(f"Заморожено {len(self.frozen_modules)} параметров")

    def unfreeze_adapter(self) -> None:
        """Разморозка параметров адаптера."""
        for name, module in self.active_adapters.items():
            for param in module.parameters():
                param.requires_grad = True

        if self.verbose:
            print(f"Разморожено {len(self.active_adapters)} адаптеров")

    def get_adapter_state(self) -> Dict[str, torch.Tensor]:
        """
        Получение состояния адаптера.

        Returns:
            Dict[str, torch.Tensor]: Состояние адаптера.
        """
        state = {}
        for name, module in self.active_adapters.items():
            state[name] = {k: v.cpu().clone() for k, v in module.state_dict().items()}
        return state

    def load_adapter_state(self, state: Dict[str, torch.Tensor]) -> None:
        """
        Загрузка состояния адаптера.

        Args:
            state: Состояние для загрузки.
        """
        for name, module_state in state.items():
            if name in self.active_adapters:
                self.active_adapters[name].load_state_dict(module_state)

    def get_memory_footprint(self) -> int:
        """
        Получение объема памяти, используемого адаптером.

        Returns:
            int: Объем памяти в байтах.
        """
        total_bytes = 0
        for module in self.active_adapters.values():
            for param in module.parameters():
                if param.data is not None:
                    total_bytes += param.data.element_size() * param.data.numel()
        return total_bytes

    def print_summary(self) -> None:
        """Вывод сводки об адаптере."""
        print("\n" + "=" * 60)
        print("Adapter Summary")
        print("=" * 60)
        print(f"Config: r={self.config.r}, alpha={self.config.lora_alpha}")
        print(f"Target modules: {self.config.target_modules}")
        print(f"Active adapters: {len(self.active_adapters)}")
        print(f"Frozen modules: {len(self.frozen_modules)}")
        print(f"Memory footprint: {self.get_memory_footprint() / 1024**2:.2f} MB")
        print("=" * 60 + "\n")


class LoRALinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.1,
        bias: bool = False,
        original_linear: Optional[nn.Linear] = None,
        init_method: str = "zero",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.scaling = lora_alpha / r
        self.init_method = init_method
        
        # Определяем устройство и dtype
        if original_linear is not None:
            self.device = device or original_linear.weight.device
            self.dtype = dtype or original_linear.weight.dtype
        else:
            self.device = device or torch.device("cpu")
            self.dtype = dtype or torch.get_default_dtype()

        if original_linear is not None:
            self.weight = original_linear.weight
            self.bias = original_linear.bias
        else:
            self.weight = nn.Parameter(torch.zeros(out_features, in_features, device=self.device, dtype=self.dtype))
            self.bias = nn.Parameter(torch.zeros(out_features, device=self.device, dtype=self.dtype)) if bias else None

        self.lora_A = nn.Parameter(torch.zeros(r, in_features, device=self.device, dtype=self.dtype))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, device=self.device, dtype=self.dtype))

        self._init_lora_weights(init_method, original_linear)

        self.dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()

    def _init_lora_weights(
        self, init_method: str, original_linear: Optional[nn.Linear]
    ) -> None:
        if init_method == "svd" and original_linear is not None:
            self._init_svd(original_linear.weight.data)
        elif init_method == "parent":
            self._init_parent(original_linear)
        elif init_method == "orthogonal":
            self._init_orthogonal()
        elif init_method == "kaiming":
            nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
            nn.init.zeros_(self.lora_B)
        else:
            nn.init.zeros_(self.lora_A)
            nn.init.zeros_(self.lora_B)

    def _init_svd(self, weight: torch.Tensor) -> None:
        # Переносим вес на устройство и dtype LoRA если нужно
        if weight.device != self.device or weight.dtype != self.dtype:
            weight = weight.to(device=self.device, dtype=self.dtype)
        U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
        rank = min(self.r, S.size(0))
        self.lora_A.data = Vh[:rank, :] * torch.sqrt(S[:rank]).unsqueeze(1)
        self.lora_B.data = U[:, :rank] * torch.sqrt(S[:rank]).unsqueeze(0)
        if rank < self.r:
            nn.init.zeros_(self.lora_A[rank:, :])
            nn.init.zeros_(self.lora_B[:, rank:])

    def _init_parent(self, original_linear: Optional[nn.Linear]) -> None:
        if original_linear is not None:
            self._init_svd(original_linear.weight.data)
        else:
            nn.init.zeros_(self.lora_A)
            nn.init.zeros_(self.lora_B)

    def _init_orthogonal(self) -> None:
        nn.init.orthogonal_(self.lora_A)
        nn.init.orthogonal_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = nn.functional.linear(x, self.weight, self.bias)
        lora_output = (
            self.dropout(x) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)
        )
        return result + lora_output * self.scaling

    def merge_weights(self) -> None:
        with torch.no_grad():
            delta_weight = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.data = self.weight.data + delta_weight
            nn.init.zeros_(self.lora_A)
            nn.init.zeros_(self.lora_B)
