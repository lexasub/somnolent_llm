"""
Конфигурация SomnolentLLM для Qwen3.5.

Архитектура:
- Гибридная: linear_attention + full_attention (Transformer)
- 24 слоя: 18 linear_attention + 6 full_attention
- Transformer слои: индексы [3, 7, 11, 15, 19, 23]
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List

import yaml


@dataclass
class EmbryogenesisConfig:
    """Конфигурация эмбриогенеза."""
    enabled: bool = True
    parent_models: List[Dict[str, Any]] = field(default_factory=list)
    lora_init_method: str = "svd"
    svd_rank: int = 32
    num_synthetic_memories: int = 1000
    dmn_temperature: float = 1.5
    memory_types: List[str] = field(
        default_factory=lambda: [
            "pattern_completion",
            "association_chains",
        ]
    )
    sleep_cycles: int = 3
    nrem_steps: int = 50
    rem_steps: int = 25
    deep_sleep_steps: int = 10
    history_device: str = "auto"
    parent_model_device: str = "cpu"
    episodic_buffer_device: str = "auto"
    clear_parent_states_after_distillation: bool = True


@dataclass
class SomnolentConfig:
    """
    Конфигурация SomnolentLLM для Qwen3.5-2B.

    Attributes:
        model_path: Путь к модели Qwen3.5-2B.
        max_position_embeddings: Максимальная длина контекста (256K).
        trust_remote_code: Доверять удаленному коду.
        torch_dtype: Тип данных ('bf16', 'fp16', 'fp32').
        device_map: Карта устройств ('auto' для multi-GPU).
        
        # Qwen3.5 специфичные параметры
        transformer_layer_indices: Индексы transformer слоёв [3, 7, 11, 15, 19, 23].
        layer_types: Список типов слоёв (linear_attention/full_attention).
        
        # LoRA
        lora_config: Конфигурация LoRA адаптера.
        
        # Somnolent
        sleep_enabled: Режим сна для консолидации.
        fatigue_monitoring: Мониторинг усталости.
    """

    # Путь к модели
    model_path: str = field(
        default_factory=lambda: os.environ.get(
            "QWEN_MODEL_PATH", "/mnt/nfs/ai/hugginface/Qwen_Qwen3.5-2B-Base"
        )
    )

    # Параметры модели
    max_position_embeddings: int = 262144  # 256K контекст
    trust_remote_code: bool = True

    # Тип данных и устройства
    torch_dtype: str = "bf16"
    device_map: str = "auto"

    # Qwen3.5: индексы transformer слоёв (full_attention)
    transformer_layer_indices: List[int] = field(
        default_factory=lambda: [3, 7, 11, 15, 19, 23]
    )
    
    # Qwen3.5: типы слоёв (заполняется автоматически)
    layer_types: List[str] = field(default_factory=list)

    # Somnolent параметры
    sleep_enabled: bool = True
    fatigue_monitoring: bool = True

    # LoRA конфигурация
    lora_config: Dict[str, Any] = field(
        default_factory=lambda: {
            "r": 32,
            "lora_alpha": 64,
            "lora_dropout": 0.05,
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "init_method": "svd",
        }
    )

    embryogenesis: Optional[EmbryogenesisConfig] = None

    # Параметры консолидации
    sleep_replay_ratio: float = 0.1
    memory_compression_ratio: float = 0.5

    # Ёмкость датасета (эпизодический буфер)
    max_dataset_capacity: int = 10000

    # Дополнительные параметры
    seed: int = 42
    verbose: bool = True

    def __post_init__(self) -> None:
        """Валидация конфигурации после инициализации."""
        self._validate_model_path()
        self._validate_dtype()
        self._init_layer_types()

    def _validate_model_path(self) -> None:
        """Проверка существования пути к модели."""
        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Модель не найдена по пути: {self.model_path}\n"
                f"Укажите правильный путь через:\n"
                f"  1. Переменную окружения QWEN_MODEL_PATH\n"
                f"  2. Параметр model_path при создании SomnolentConfig\n"
                f"  3. YAML конфигурационный файл"
            )

    def _validate_dtype(self) -> None:
        """Проверка типа данных."""
        valid_dtypes = ["bf16", "fp16", "fp32"]
        if self.torch_dtype not in valid_dtypes:
            raise ValueError(
                f"Недопустимый torch_dtype: {self.torch_dtype}. "
                f"Допустимые значения: {valid_dtypes}"
            )

    def _init_layer_types(self) -> None:
        """Инициализация layer_types для Qwen3.5."""
        # Паттерн: L-L-L-F-L-L-L-F-L-L-L-F-L-L-L-F-L-L-L-F-L-L-L-F
        # L = linear_attention (frozen), F = full_attention (Transformer, trainable)
        self.layer_types = []
        for i in range(24):
            if i in self.transformer_layer_indices:
                self.layer_types.append("full_attention")
            else:
                self.layer_types.append("linear_attention")

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "SomnolentConfig":
        """
        Загрузка конфигурации из YAML файла.

        Args:
            yaml_path: Путь к YAML файлу.

        Returns:
            SomnolentConfig: Объект конфигурации.
        """
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"YAML конфигурация не найдена: {yaml_path}")

        with open(path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)

        # Извлекаем embryogenesis конфиг
        embryogenesis_dict = config_dict.pop("embryogenesis", None)
        if embryogenesis_dict:
            config_dict["embryogenesis"] = EmbryogenesisConfig(**embryogenesis_dict)

        # Извлекаем transformer_layer_indices если указан
        if "transformer_layer_indices" in config_dict:
            config_dict["transformer_layer_indices"] = config_dict.pop("transformer_layer_indices")

        return cls(**config_dict)

    def to_yaml(self, yaml_path: str) -> None:
        """Сохранение конфигурации в YAML."""
        config_dict = {
            "model_path": self.model_path,
            "max_position_embeddings": self.max_position_embeddings,
            "trust_remote_code": self.trust_remote_code,
            "torch_dtype": self.torch_dtype,
            "device_map": self.device_map,
            "transformer_layer_indices": self.transformer_layer_indices,
            "sleep_enabled": self.sleep_enabled,
            "fatigue_monitoring": self.fatigue_monitoring,
            "lora_config": self.lora_config,
            "sleep_replay_ratio": self.sleep_replay_ratio,
            "memory_compression_ratio": self.memory_compression_ratio,
            "seed": self.seed,
            "verbose": self.verbose,
        }

        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)

    def get_torch_dtype(self):
        """Получение torch dtype."""
        import torch

        dtype_map = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        return dtype_map.get(self.torch_dtype, torch.bfloat16)

    def is_layer_transformer(self, layer_idx: int) -> bool:
        """Проверка, является ли слой Transformer."""
        return layer_idx in self.transformer_layer_indices

    def is_layer_linear(self, layer_idx: int) -> bool:
        """Проверка, является ли слой Linear Attention."""
        return layer_idx not in self.transformer_layer_indices
