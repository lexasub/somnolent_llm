"""
Адаптер для Qwen3.5 архитектуры.

Гибридная архитектура:
- linear_attention (Mamba-like) — frozen
- full_attention (Transformer) — trainable с LoRA

Transformer слои: индексы [3, 7, 11, 15, 19, 23]
"""

import re
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from transformers import AutoConfig

from .base_adapter import BaseAdapter, AdapterConfig, LoRALinear


@dataclass
class Qwen35Config(AdapterConfig):
    """Конфигурация адаптера для Qwen3.5."""
    r: int = 32
    lora_alpha: float = 64
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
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
    
    # Qwen3.5 специфичные
    transformer_layer_indices: List[int] = field(
        default_factory=lambda: [3, 7, 11, 15, 19, 23]
    )
    num_layers: int = 24
    model_path: Optional[str] = None


@dataclass
class LayerInfo:
    """Информация о слое."""
    index: int
    layer_type: str  # "transformer" или "linear"
    trainable: bool = False
    frozen: bool = True


class Qwen35Adapter(BaseAdapter):
    """
    LoRA адаптер для Qwen3.5-2B.
    
    Особенности:
    - linear_attention слои: frozen (Subconscious Core)
    - full_attention слои: trainable с LoRA (Conscious Layer)
    - MLP компоненты (gate/up/down): trainable во всех слоях
    """

    def __init__(
        self,
        config: Qwen35Config,
        model: Optional[nn.Module] = None,
        verbose: bool = True,
    ) -> None:
        super().__init__(config, model, verbose)

        self.config: Qwen35Config = config
        self.layer_info: List[LayerInfo] = []
        self.linear_layers: Set[int] = set()
        self.transformer_layers: Set[int] = set()

        # Парсинг конфигурации
        self._parse_layer_types()

    def _parse_layer_types(self) -> None:
        """Парсинг типов слоёв из transformer_layer_indices."""
        for idx in range(self.config.num_layers):
            is_transformer = idx in self.config.transformer_layer_indices
            layer_type = "transformer" if is_transformer else "linear"
            
            layer_info = LayerInfo(
                index=idx,
                layer_type=layer_type,
                trainable=is_transformer,
                frozen=not is_transformer,
            )
            self.layer_info.append(layer_info)
            
            if is_transformer:
                self.transformer_layers.add(idx)
            else:
                self.linear_layers.add(idx)
        
        if self.verbose:
            print(f"Qwen3.5 Adapter initialized:")
            print(f"  Total layers: {self.config.num_layers}")
            print(f"  Transformer layers: {sorted(self.transformer_layers)}")
            print(f"  Linear layers: {sorted(self.linear_layers)}")

    def apply_adapter(self, module: nn.Module, module_name: str) -> nn.Module:
        """
        Применение адаптера к модулю.

        Args:
            module: Модуль для адаптации.
            module_name: Имя модуля.

        Returns:
            nn.Module: Адаптированный модуль.
        """
        # Извлекаем индекс слоя
        layer_idx = self._extract_layer_index(module_name)

        if layer_idx is None:
            return module

        # Проверяем тип слоя
        if layer_idx in self.transformer_layers:
            # Transformer слой — применяем LoRA ко всем target модулям
            return self._apply_lora(module, module_name)
        else:
            # Linear слой — применяем LoRA только к MLP (gate/up/down)
            return self._apply_lora_to_mlp_only(module, module_name)

    def _extract_layer_index(self, module_name: str) -> Optional[int]:
        """Извлечение индекса слоя из имени модуля."""
        match = re.search(r"layers\.(\d+)", module_name)
        return int(match.group(1)) if match else None

    def _apply_lora(
        self,
        module: nn.Module,
        module_name: str,
    ) -> nn.Module:
        """Применение LoRA ко всем target модулям."""
        for target in self.config.target_modules:
            self._replace_linear_with_lora(module, target, module_name)
        return module

    def _apply_lora_to_mlp_only(
        self,
        module: nn.Module,
        module_name: str,
    ) -> nn.Module:
        """Применение LoRA только к MLP модулям (для linear_attention слоёв)."""
        mlp_modules = ["gate_proj", "up_proj", "down_proj"]
        for target in mlp_modules:
            self._replace_linear_with_lora(module, target, module_name)
        return module

    def _replace_linear_with_lora(
        self,
        parent: nn.Module,
        target_name: str,
        parent_name: str,
    ) -> None:
        """Замена Linear на LoRALinear."""
        for name, child in parent.named_children():
            full_name = f"{parent_name}.{name}"

            # Проверка: имя совпадает или заканчивается на target_name
            if (name == target_name or full_name.endswith(f".{target_name}")) and isinstance(child, nn.Linear):
                lora_layer = LoRALinear(
                    in_features=child.in_features,
                    out_features=child.out_features,
                    r=self.config.r,
                    lora_alpha=self.config.lora_alpha,
                    lora_dropout=self.config.lora_dropout,
                    bias=child.bias is not None,
                    original_linear=child,
                    init_method=self.config.init_method,
                    device=child.weight.device,
                    dtype=child.weight.dtype,
                )

                setattr(parent, name, lora_layer)
                self.active_adapters[full_name] = lora_layer

                if self.verbose:
                    print(f"  LoRA applied: {full_name}")

            elif len(list(child.children())) > 0:
                self._replace_linear_with_lora(child, target_name, full_name)

    def freeze_model(self) -> None:
        """Заморозка всех весов модели."""
        if self.model is None:
            return

        for param in self.model.parameters():
            param.requires_grad = False

        if self.verbose:
            print("Model frozen")

    def get_trainable_layers(self) -> List[str]:
        """
        Получение списка обучаемых слоев.

        Returns:
            List[str]: Имена обучаемых слоев (Transformer + MLP).
        """
        trainable = []
        for idx in range(self.config.num_layers):
            if idx in self.transformer_layers:
                # Transformer слои — все target модули
                for target in self.config.target_modules:
                    trainable.append(f"model.layers.{idx}.self_attn.{target}")
                trainable.append(f"model.layers.{idx}.mlp.gate_proj")
                trainable.append(f"model.layers.{idx}.mlp.up_proj")
                trainable.append(f"model.layers.{idx}.mlp.down_proj")
            else:
                # Linear слои — только MLP
                trainable.append(f"model.layers.{idx}.mlp.gate_proj")
                trainable.append(f"model.layers.{idx}.mlp.up_proj")
                trainable.append(f"model.layers.{idx}.mlp.down_proj")
        return trainable

    def unfreeze_adapter(self) -> None:
        """Разморозка LoRA адаптеров."""
        for name, param in self.model.named_parameters():
            # Исправлено: "lora" вместо "lora_" (находит lora_A и lora_B)
            if "lora" in name:
                param.requires_grad = True

        if self.verbose:
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.model.parameters())
            print(f"Adapter unfrozen: {trainable}/{total} parameters trainable")

    def get_adapter_state(self) -> Dict[str, torch.Tensor]:
        """Получение состояния LoRA адаптеров."""
        state = {}
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear):
                state[f"{name}.lora_A"] = module.lora_A.detach().clone()
                state[f"{name}.lora_B"] = module.lora_B.detach().clone()
        return state

    def load_adapter_state(self, state: Dict[str, torch.Tensor]) -> None:
        """Загрузка состояния LoRA адаптеров."""
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear):
                key_A = f"{name}.lora_A"
                key_B = f"{name}.lora_B"
                if key_A in state and key_B in state:
                    with torch.no_grad():
                        module.lora_A.copy_(state[key_A])
                        module.lora_B.copy_(state[key_B])

    def get_memory_footprint(self) -> int:
        """Размер памяти адаптера в байтах."""
        total_bytes = 0
        for module in self.active_adapters.values():
            if isinstance(module, LoRALinear):
                total_bytes += module.lora_A.numel() * module.lora_A.element_size()
                total_bytes += module.lora_B.numel() * module.lora_B.element_size()
        return total_bytes

    def print_architecture_summary(self) -> None:
        """Вывод сводки архитектуры адаптера."""
        print("\n" + "=" * 60)
        print("Qwen3.5 Adapter Architecture Summary")
        print("=" * 60)
        print(f"Transformer layers (full_attention): {sorted(self.transformer_layers)}")
        print(f"Linear layers (linear_attention): {sorted(self.linear_layers)}")
        print(f"Total LoRA adapters: {len(self.active_adapters)}")
        
        # Подсчёт по типам
        transformer_adapters = sum(
            1 for name in self.active_adapters.keys()
            if any(f"layers.{i}." in name for i in self.transformer_layers)
        )
        linear_adapters = len(self.active_adapters) - transformer_adapters
        
        print(f"  - In transformer layers: {transformer_adapters}")
        print(f"  - In linear layers: {linear_adapters}")
        print(f"Memory footprint: {self.get_memory_footprint() / 1024**2:.2f} MB")
        print("=" * 60 + "\n")
