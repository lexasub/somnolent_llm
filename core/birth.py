"""
SomnolentBirth - Менеджер эмбриогенеза модели для Qwen3.5.

Реализует 3 фазы рождения модели:
1. Genetic Phase - загрузка наследственных знаний от родительских моделей
2. Synthesis Phase - генерация врождённых паттернов (синтетических воспоминаний)
3. Awakening Phase - первый цикл сна для консолидации знаний
"""

import sys
from pathlib import Path
project_root = str(Path(__file__).parent.parent.resolve())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import time
import os
from datetime import datetime
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn


LOG_FILE = os.environ.get("SOMNOLENT_LOG", None)


def log(msg: str, level: str = "INFO") -> None:
    """Логирование в консоль и опционально в файл."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    formatted = f"[{timestamp}] [{level}] {msg}"
    print(formatted)
    if LOG_FILE:
        Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a") as f:
            f.write(formatted + "\n")


from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from utils.config import SomnolentConfig
from adapters.qwen35_adapter import Qwen35Adapter, Qwen35Config
from memory.dmn_generator import DMNDreamGenerator
from memory.episodic_buffer import (
    EpisodicBuffer,
    EpisodicBufferConfig,
    EpisodicMemory,
)
from .sleep_engine import SleepEngine, SleepConfig
from .csqn_optimizer import CSQNOptimizer


@dataclass
class EmbryogenesisConfig:
    enabled: bool = True
    parent_models: List[Dict[str, Any]] = field(default_factory=list)
    lora_init_method: str = "svd"
    svd_rank: int = 32
    num_synthetic_memories: int = 1000
    dmn_temperature: float = 1.5
    dmn_device: str = "auto"  # Авто-определение устройства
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
    history_device: str = "auto"  # Авто-определение устройства
    parent_model_device: str = "auto"  # Авто-определение устройства
    clear_parent_states_after_distillation: bool = True
    episodic_buffer_device: str = "auto"  # Авто-определение устройства


class SomnolentBirth:
    def __init__(self, config: SomnolentConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.adapter = None
        self.somnolent = None
        self.dmn = None
        self.episodic_buffer = None
        self.sleep_engine = None
        self.embryo_config = EmbryogenesisConfig()
        self.parent_states = {}
        self._original_device_map = None
        self.verbose = getattr(config, 'verbose', True)

        # Авто-определение устройств если указано "auto"
        self._auto_configure_devices()
    
    def _auto_configure_devices(self):
        """Авто-определение устройств для multi-GPU конфигурации."""
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            if num_gpus >= 1:
                # Используем первый GPU для основных задач
                primary_gpu = f"cuda:{min(0, num_gpus-1)}"
                # Используем второй GPU если доступен
                secondary_gpu = f"cuda:{min(1, num_gpus-1)}" if num_gpus >= 2 else primary_gpu
            else:
                primary_gpu = "cpu"
                secondary_gpu = "cpu"
        else:
            primary_gpu = "cpu"
            secondary_gpu = "cpu"
        
        # Применяем авто-конфигурацию
        if self.embryo_config.dmn_device == "auto":
            self.embryo_config.dmn_device = primary_gpu
        if self.embryo_config.history_device == "auto":
            self.embryo_config.history_device = primary_gpu
        if self.embryo_config.parent_model_device == "auto":
            self.embryo_config.parent_model_device = "cpu"  # Родительские модели на CPU для экономии GPU
        if self.embryo_config.episodic_buffer_device == "auto":
            self.embryo_config.episodic_buffer_device = secondary_gpu
        
        print(f"Auto-configured devices:")
        print(f"  dmn_device: {self.embryo_config.dmn_device}")
        print(f"  history_device: {self.embryo_config.history_device}")
        print(f"  parent_model_device: {self.embryo_config.parent_model_device}")
        print(f"  episodic_buffer_device: {self.embryo_config.episodic_buffer_device}")

    def genetic_phase(
        self,
        parent_models: List[str],
        lora_init_method: str = "svd",
        svd_rank: Optional[int] = None,
    ) -> "SomnolentBirth":
        """
        Фаза 1: Наследственность через SVD из родительской модели.
        
        Поддерживает два режима:
        1. Same architecture: SVD инициализация из весов того же слоя
        2. Cross-architecture: SVD от собственных весов эмбриона
        
        Args:
            parent_models: Пути к родительским моделям
            lora_init_method: Метод инициализации ("svd", "zero", "orthogonal")
            svd_rank: Ранг SVD аппроксимации (по умолчанию = lora_config.r)
        """
        import psutil

        def mem_report(prefix=""):
            proc = psutil.Process()
            ram_gb = proc.memory_info().rss / 1024**3
            msg = f"{prefix} RAM used: {ram_gb:.1f} GB"
            print(msg)
            log(msg)

        def device_report(prefix=""):
            if self.model is not None:
                devices = {}
                for p in self.model.parameters():
                    d = str(p.device)
                    devices[d] = devices.get(d, 0) + p.numel()
                msg = f"{prefix} Model devices: {devices}"
                print(msg)
                log(msg)
                if torch.cuda.is_available():
                    for i in range(torch.cuda.device_count()):
                        alloc = torch.cuda.memory_allocated(i) / 1024**3
                        reserved = torch.cuda.memory_reserved(i) / 1024**3
                        msg = (
                            f"  GPU {i}: {alloc:.1f}GB alloc, {reserved:.1f}GB reserved"
                        )
                        print(msg)
                        log(msg)

        print("\n" + "=" * 60)
        print("GENETIC PHASE: Loading hereditary knowledge")
        print("=" * 60)
        log("=" * 60)
        log("GENETIC PHASE START")
        log("=" * 60)
        mem_report("Start: ")
        device_report("Start: ")

        # Загружаем модель и токенизатор
        print(f"Loading model from: {self.config.model_path}")

        device_map = self.config.device_map
        if device_map in ("gpu0_first", "prefer_5090", "auto"):
            device_map = "cuda:0"
            print(f"  device_map: GPU 0 only (force single GPU)")

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            trust_remote_code=True,
            torch_dtype=self.config.get_torch_dtype(),
            device_map=device_map,
            max_memory={0: "30GB"},
        )

        print(f"Loading tokenizer from: {self.config.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_path,
            trust_remote_code=True,
        )

        # Создаём LoRA адаптер
        lora_config = self.config.lora_config.copy()
        lora_config["init_method"] = "zero"  # Сначала zero, потом применим SVD вручную

        adapter_config = Qwen35Config(
            r=lora_config.get("r", 32),
            lora_alpha=lora_config.get("lora_alpha", 64),
            lora_dropout=lora_config.get("lora_dropout", 0.05),
            target_modules=lora_config.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
            init_method="zero",
            model_path=self.config.model_path,
            transformer_layer_indices=self.config.transformer_layer_indices,
        )

        self.adapter = Qwen35Adapter(
            config=adapter_config,
            model=self.model,
            verbose=True,
        )

        self.adapter.freeze_model()

        print("\nApplying LoRA adapters...")
        for name, module in self.model.named_modules():
            self.adapter.apply_adapter(module, name)

        self.adapter.unfreeze_adapter()

        # Применяем SVD инициализацию из родительской модели
        if lora_init_method == "svd" and parent_models:
            self._apply_svd_from_parent(
                parent_path=parent_models[0],
                svd_rank=svd_rank or lora_config.get("r", 32),
            )

        print(f"\nGenetic phase complete!")
        print(f"  Parent models: {parent_models}")
        print(f"  LoRA init method: {lora_init_method}")

        return self

    def _extract_layer_index(self, module_name: str) -> Optional[int]:
        """
        Извлекает индекс слоя из имени модуля.
        
        Args:
            module_name: Имя модуля (например, 'model.layers.5.self_attn.q_proj')
        
        Returns:
            Индекс слоя или None
        """
        import re
        match = re.search(r"layers\.(\d+)", module_name)
        return int(match.group(1)) if match else None

    def _apply_svd_from_parent(
        self,
        parent_path: str,
        svd_rank: int,
    ) -> None:
        """
        SVD инициализация LoRA весов из родительской модели.
        
        Поддерживает два режима:
        1. Same architecture: прямое применение SVD к соответствующим слоям
        2. Cross-architecture: через projection matrix (если hidden_size различается)
        
        Args:
            parent_path: Путь к родительской модели
            svd_rank: Ранг SVD аппроксимации
        """
        import gc
        
        print(f"\nApplying SVD initialization from parent: {parent_path}")
        print(f"  SVD rank: {svd_rank}")

        # Загружаем конфигурации для проверки совместимости
        embryo_config = AutoConfig.from_pretrained(
            self.config.model_path,
            trust_remote_code=True,
        )
        parent_config = AutoConfig.from_pretrained(
            parent_path,
            trust_remote_code=True,
        )

        # Qwen3.5 имеет вложенную структуру: text_config содержит hidden_size
        embryo_hidden = getattr(embryo_config, 'hidden_size', None) or getattr(embryo_config.text_config, 'hidden_size', 2048)
        parent_hidden = getattr(parent_config, 'hidden_size', None) or getattr(parent_config.text_config, 'hidden_size', 2560)

        print(f"  Embryo hidden size: {embryo_hidden}")
        print(f"  Parent hidden size: {parent_hidden}")

        same_architecture = (embryo_hidden == parent_hidden)

        if same_architecture:
            print("  Mode: Same-architecture SVD transfer")
            self._svd_same_architecture(parent_path, svd_rank)
        else:
            print("  Mode: Cross-architecture SVD transfer (via projection)")
            self._svd_cross_architecture(parent_path, svd_rank, embryo_hidden, parent_hidden)
        
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print("✅ SVD initialization complete")

    def _svd_same_architecture(
        self,
        parent_path: str,
        svd_rank: int,
    ) -> None:
        """
        SVD инициализация для моделей с одинаковой архитектурой.
        
        Для каждого LoRA слоя:
        1. Загружаем вес из родителя
        2. Применяем SVD: W = U @ S @ Vh
        3. Инициализируем LoRA: A = Vh[:r] * √S, B = U[:, :r] * √S
        """
        from adapters.base_adapter import LoRALinear
        
        print(f"\n  Loading parent model (CPU for memory efficiency)...")
        parent_model = AutoModelForCausalLM.from_pretrained(
            parent_path,
            torch_dtype=torch.float32,  # FP32 для точности SVD
            device_map="cpu",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        
        parent_state = parent_model.state_dict()
        target_modules = self.config.lora_config.get("target_modules", [])

        # Получаем transformer_layer_indices для фильтрации
        transformer_indices = self.config.lora_config.get("transformer_layer_indices", None)
        if not transformer_indices and hasattr(self.config, 'transformer_layer_indices'):
            transformer_indices = self.config.transformer_layer_indices

        initialized_count = 0

        for name, module in self.model.named_modules():
            # Проверяем, является ли модуль LoRA слоем
            if not isinstance(module, LoRALinear):
                continue

            # Проверяем, является ли модуль target для LoRA
            if not any(target in name for target in target_modules):
                continue
            
            # Для Qwen3.5: проверяем индекс слоя (только full_attention)
            if transformer_indices:
                layer_idx = self._extract_layer_index(name)
                if layer_idx is not None and layer_idx not in transformer_indices:
                    continue  # Пропускаем linear_attention слои

            # Ищем соответствующий вес в родителе
            parent_weight_name = name + ".weight"

            if parent_weight_name in parent_state:
                W_parent = parent_state[parent_weight_name]

                # SVD разложение
                try:
                    U, S, Vh = torch.linalg.svd(W_parent.float(), full_matrices=False)

                    # Берём top-r компонентов
                    rank = min(svd_rank, S.size(0))
                    sqrt_S = torch.sqrt(S[:rank])

                    # Инициализация LoRA
                    # A: (rank, in_features) = Vh[:r] * √S
                    # B: (out_features, rank) = U[:, :r] * √S
                    lora_A = (Vh[:rank, :] * sqrt_S.unsqueeze(1)).to(module.lora_A.dtype)
                    lora_B = (U[:, :rank] * sqrt_S.unsqueeze(0)).to(module.lora_B.dtype)

                    with torch.no_grad():
                        module.lora_A.copy_(lora_A)
                        module.lora_B.copy_(lora_B)

                    initialized_count += 1

                    if initialized_count % 10 == 0:
                        print(f"    Initialized {initialized_count} layers...")

                except Exception as e:
                    print(f"    Warning: SVD failed for {name}: {e}")

        del parent_model

        print(f"  Initialized {initialized_count} LoRA layers via SVD")

    def _svd_cross_architecture(
        self,
        parent_path: str,
        svd_rank: int,
        embryo_hidden: int,
        parent_hidden: int,
    ) -> None:
        """
        Cross-architecture SVD инициализация через projection matrix.
        
        Стратегия:
        1. Загружаем embedding веса из обеих моделей
        2. Строим projection matrix P: parent_hidden → embryo_hidden
        3. Для каждого слоя: W_embryo ≈ P @ W_parent @ P^T
        4. Применяем SVD к W_embryo для инициализации LoRA
        
        Альтернатива (более простая):
        - Инициализируем LoRA через SVD от собственных весов эмбриона,
          но с увеличенным rank для компенсации потери информации
        """
        from adapters.base_adapter import LoRALinear

        print(f"\n  Architectures differ, using hybrid initialization...")
        print(f"  Strategy: SVD from embryo weights with enhanced rank")

        target_modules = self.config.lora_config.get("target_modules", [])

        # Получаем transformer_layer_indices для фильтрации
        transformer_indices = self.config.lora_config.get("transformer_layer_indices", None)
        if not transformer_indices and hasattr(self.config, 'transformer_layer_indices'):
            transformer_indices = self.config.transformer_layer_indices
        
        initialized_count = 0

        # Получаем веса эмбриона для SVD
        embryo_state = self.model.state_dict()

        for name, module in self.model.named_modules():
            if not isinstance(module, LoRALinear):
                continue

            if not any(target in name for target in target_modules):
                continue

            # Для Qwen3.5: проверяем индекс слоя
            # Attention модули (q/k/v/o_proj) — только в transformer слоях
            # MLP модули (gate/up/down_proj) — во всех слоях
            if transformer_indices:
                layer_idx = self._extract_layer_index(name)
                if layer_idx is not None:
                    # Проверяем, является ли модуль attention
                    is_attention = any(attn in name for attn in ["q_proj", "k_proj", "v_proj", "o_proj"])
                    if is_attention and layer_idx not in transformer_indices:
                        continue  # Пропускаем attention в linear_attention слоях

            # Получаем оригинальный вес из эмбриона
            weight_name = name + ".weight"

            if weight_name in embryo_state:
                W_embryo = embryo_state[weight_name]

                try:
                    # SVD разложение веса эмбриона
                    U, S, Vh = torch.linalg.svd(W_embryo.float(), full_matrices=False)

                    # Берём top-r компонентов
                    rank = min(svd_rank, S.size(0))
                    sqrt_S = torch.sqrt(S[:rank])

                    # Инициализация LoRA
                    # SVD даёт W ≈ lora_B @ lora_A, но LoRA выход = (B@A) * scaling
                    # Чтобы дельта была небольшой (~10% от веса), нормализуем на норму веса
                    lora_A = (Vh[:rank, :] * sqrt_S.unsqueeze(1)).to(module.lora_A.dtype)
                    lora_B = (U[:, :rank] * sqrt_S.unsqueeze(0)).to(module.lora_B.dtype)
                    
                    # Нормализация: делим на норму веса * коэффициент
                    # scaling = lora_alpha / r = 64/32 = 2
                    # target_delta_ratio = 0.1 (10% от веса)
                    weight_norm = W_embryo.norm()
                    target_delta_ratio = 0.1  # Дельта = 10% от нормы веса
                    scaling = module.scaling
                    
                    # lora_output = (B@A) * scaling ≈ weight_norm * scaling / norm_factor
                    # Хотим: lora_output ≈ weight_norm * target_delta_ratio
                    # => norm_factor = scaling / target_delta_ratio = 2 / 0.1 = 20
                    norm_factor = scaling / target_delta_ratio
                    lora_A = lora_A / norm_factor
                    lora_B = lora_B / norm_factor

                    with torch.no_grad():
                        module.lora_A.copy_(lora_A)
                        module.lora_B.copy_(lora_B)

                    initialized_count += 1

                    if self.verbose and initialized_count % 10 == 0:
                        print(f"    Initialized {initialized_count} layers...")

                except Exception as e:
                    if self.verbose:
                        print(f"    Warning: SVD failed for {name}: {e}")

        print(f"  Initialized {initialized_count} LoRA layers via embryo SVD")
        print(f"  Note: For better cross-arch transfer, consider pre-training")

    def load_parent_states(
        self,
        parent_path: str,
        weight: float = 1.0,
    ) -> "SomnolentBirth":
        print(f"\nLoading parent model states from: {parent_path}")
        import gc

        try:
            parent_model = AutoModelForCausalLM.from_pretrained(
                parent_path,
                trust_remote_code=True,
                torch_dtype=self.config.get_torch_dtype(),
                device_map=self.embryo_config.parent_model_device,
            )

            state_dict = {
                name: param.data.clone()
                for name, param in parent_model.named_parameters()
            }

            self.parent_states[parent_path] = {
                "state_dict": state_dict,
                "weight": weight,
            }

            del parent_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"  Loaded {len(state_dict)} parameters with weight {weight}")

        except Exception as e:
            print(f"  Warning: Could not load parent model {parent_path}: {e}")
            print(f"  Continuing without parent knowledge transfer")

        return self

    def apply_parent_distillation(
        self,
        layer_name: str,
    ) -> None:
        if not self.parent_states or self.adapter is None:
            return

        for parent_path, parent_info in self.parent_states.items():
            weight = parent_info.get("weight", 1.0)
            state_dict = parent_info.get("state_dict", {})

            if layer_name in state_dict:
                target_param = None
                for name, module in self.adapter.active_adapters.items():
                    if layer_name in name:
                        target_param = module
                        break

                if target_param is not None:
                    parent_weight = state_dict[layer_name]
                    with torch.no_grad():
                        delta = (target_param.lora_B @ target_param.lora_A) * weight
                        target_param.lora_B.data += (delta @ parent_weight)[
                            : delta.shape[0], : delta.shape[1]
                        ]

                    print(f"  Applied distillation from {parent_path[:30]}...")

    def synthesis_phase(
        self,
        num_synthetic_memories: int = 1000,
        dmn_temperature: float = 1.5,
        dmn_device: str = "cuda:0",
        memory_types: List[str] = None,
    ) -> "SomnolentBirth":
        import psutil

        def mem_report(prefix=""):
            proc = psutil.Process()
            ram_gb = proc.memory_info().rss / 1024**3
            msg = f"{prefix} RAM used: {ram_gb:.1f} GB"
            print(msg)
            log(msg)

        def device_report(prefix=""):
            if self.model is not None:
                devices = {}
                for p in self.model.parameters():
                    d = str(p.device)
                    devices[d] = devices.get(d, 0) + p.numel()
                msg = f"{prefix} Model devices: {devices}"
                print(msg)
                log(msg)

        print("\n" + "=" * 60)
        print("SYNTHESIS PHASE: Generating innate patterns")
        print("=" * 60)
        log("=" * 60)
        log("SYNTHESIS PHASE START")
        log("=" * 60)
        mem_report("Start: ")
        device_report("Start: ")

        self.embryo_config.num_synthetic_memories = num_synthetic_memories
        self.embryo_config.dmn_temperature = dmn_temperature
        self.embryo_config.dmn_device = dmn_device
        self.embryo_config.memory_types = memory_types or [
            "pattern_completion",
            "association_chains",
        ]

        # Загрузить токенизатор если ещё не загружен
        if self.tokenizer is None:
            print(f"Loading tokenizer from: {self.config.model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_path,
                trust_remote_code=True,
            )

        # Инициализировать модель и адаптер если ещё не загружены
        if self.model is None:
            print(f"Loading model from: {self.config.model_path}")
            from transformers import AutoModelForCausalLM

            device_map = self.config.device_map
            max_memory = None
            if device_map in ("gpu0_first", "prefer_5090", "auto"):
                print(f"  Loading entire model on cuda:0 (31GB available, model ~8GB)")
                device_map = "cuda:0"
                max_memory = {0: "30GB"}

            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_path,
                trust_remote_code=True,
                torch_dtype=self.config.get_torch_dtype(),
                device_map=device_map,
                max_memory=max_memory,
            )

        # Инициализировать адаптер если ещё не создан
        if self.adapter is None:
            from adapters.qwen35_adapter import Qwen35Adapter, Qwen35Config

            lora_config = self.config.lora_config.copy()
            adapter_config = Qwen35Config(
                r=lora_config.get("r", 16),
                lora_alpha=lora_config.get("lora_alpha", 32),
                lora_dropout=lora_config.get("lora_dropout", 0.1),
                target_modules=lora_config.get(
                    "target_modules",
                    ["q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                ),
                init_method="svd",
                model_path=self.config.model_path,
            )
            self.adapter = Qwen35Adapter(
                config=adapter_config,
                model=self.model,
                verbose=True,
            )
            self.adapter.freeze_model()
            print("\nApplying LoRA adapters...")
            for name, module in self.model.named_modules():
                if any(target in name for target in adapter_config.target_modules):
                    self.adapter.apply_adapter(module, name)
            self.adapter.unfreeze_adapter()

        vocab_size = len(self.tokenizer)
        # Qwen3.5: hidden_size может быть в text_config
        hidden_size = getattr(self.model.config, 'hidden_size', None) or getattr(self.model.config.text_config, 'hidden_size', 2048)
        dmn_dev = torch.device(dmn_device)

        print(
            f"Initializing DMN generator (vocab_size={vocab_size}, device={dmn_device})..."
        )
        self.dmn = DMNDreamGenerator(
            vocab_size=vocab_size,
            d_model=hidden_size,
            n_layers=2,
            n_heads=4,
            max_len=256,
            device=dmn_dev,
            temperature=self.embryo_config.dmn_temperature,
        )
        mem_report("After DMN init: ")

        use_model = self.model is not None
        mem_report("Before pattern gen: ")

        print(
            f"Generating {self.embryo_config.num_synthetic_memories} synthetic memories..."
        )
        synthetic_memories = self._generate_innate_patterns(
            num_memories=self.embryo_config.num_synthetic_memories,
            memory_types=self.embryo_config.memory_types,
            use_model=use_model,
        )
        mem_report("After pattern gen: ")

        episodic_config = EpisodicBufferConfig(
            max_capacity=self.embryo_config.num_synthetic_memories * 2,
            max_memory_gb=4.0,
            device=torch.device(self.embryo_config.episodic_buffer_device),
        )

        self.episodic_buffer = EpisodicBuffer(config=episodic_config)

        print(f"Storing memories in episodic buffer...")
        for i, memory in enumerate(synthetic_memories):
            self.episodic_buffer.store(
                memory.inputs,
                memory.outputs,
                layer_idx=0,
                priority=memory.priority,
            )
            if (i + 1) % 100 == 0:
                print(f"  Stored {i + 1}/{len(synthetic_memories)} memories")
                mem_report(f"  After {i + 1} memories: ")

        print(f"\nSynthesis phase complete!")
        print(f"  Synthetic memories: {len(synthetic_memories)}")
        print(f"  Memory types: {self.embryo_config.memory_types}")

        if (
            self.embryo_config.clear_parent_states_after_distillation
            and self.parent_states
        ):
            print(f"  Clearing parent states to free CPU memory...")
            self.parent_states.clear()
            import gc

            gc.collect()
            torch.cuda.empty_cache()

        return self

    def _generate_innate_patterns(
        self,
        num_memories: int,
        memory_types: List[str],
        use_model: bool = False,
    ) -> List[EpisodicMemory]:
        memories = []

        for memory_type in memory_types:
            if memory_type == "pattern_completion":
                num = num_memories // len(memory_types)
                memories.extend(self._generate_pattern_completion(num, use_model))
            elif memory_type == "association_chains":
                num = num_memories // len(memory_types)
                memories.extend(self._generate_association_chains(num, use_model))

        return memories

    def _generate_pattern_completion(
        self, num: int, use_model: bool = False
    ) -> List[EpisodicMemory]:
        memories = []

        if use_model and self.model is not None and self.tokenizer is not None:
            print("  Using model-based pattern completion generation...")
            memories = self._generate_model_based_patterns(num, "pattern_completion")
        else:
            device = (
                self.model.device if self.model is not None else torch.device("cpu")
            )
            # Используем hidden_size модели для правильной размерности
            hidden_size = (
                getattr(self.model.config, "hidden_size", 3136)
                if self.model is not None
                else 3136
            )
            for i in range(num):
                seq_len = 32 + (i % 64)
                inputs = torch.randn(seq_len, hidden_size, device=device)
                outputs = torch.randn(seq_len, hidden_size, device=device)

                memory = EpisodicMemory(
                    inputs=inputs,
                    outputs=outputs,
                    layer_idx=i % 12,
                    timestamp=i,
                    priority=0.8 + (i % 20) * 0.01,
                )
                memories.append(memory)

        return memories

    def _generate_association_chains(
        self, num: int, use_model: bool = False
    ) -> List[EpisodicMemory]:
        memories = []

        if use_model and self.model is not None and self.tokenizer is not None:
            print("  Using model-based association chain generation...")
            memories = self._generate_model_based_patterns(num, "association_chains")
        else:
            device = (
                self.model.device if self.model is not None else torch.device("cpu")
            )
            # Используем hidden_size модели для правильной размерности
            hidden_size = (
                getattr(self.model.config, "hidden_size", 3136)
                if self.model is not None
                else 3136
            )
            for i in range(num):
                seq_len = 16 + (i % 32)
                inputs = torch.randn(seq_len, hidden_size, device=device)
                outputs = torch.randn(seq_len, hidden_size, device=device)

                memory = EpisodicMemory(
                    inputs=inputs,
                    outputs=outputs,
                    layer_idx=i % 12,
                    timestamp=i + 10000,
                    priority=0.7 + (i % 20) * 0.01,
                )
                memories.append(memory)

        return memories

    def _temporarily_consolidate_model(self, target_device: str = "cuda:0"):
        print(f"    Consolidating model to {target_device}...")
        self.model = self.model.to(target_device)
        torch.cuda.empty_cache()
        print(f"    Model consolidated to {target_device}")

    def _get_model_device(self) -> torch.device:
        """Получает устройство входного слоя (embed_tokens)."""
        if self.model is None:
            return torch.device("cpu")
        if hasattr(self.model, "hf_device_map") and self.model.hf_device_map:
            if "model.embed_tokens" in self.model.hf_device_map:
                embed_device = self.model.hf_device_map["model.embed_tokens"]
                return torch.device(embed_device)
            if "backbone.embed_tokens" in self.model.hf_device_map:
                embed_device = self.model.hf_device_map["backbone.embed_tokens"]
                return torch.device(embed_device)
            first_device = next(iter(self.model.hf_device_map.values()))
            return torch.device(first_device)
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _get_last_layer_device(self) -> torch.device:
        """Получает устройство последнего слоя модели (где находится output)."""
        if self.model is None:
            return torch.device("cpu")
        if hasattr(self.model, "hf_device_map") and self.model.hf_device_map:
            # Ищем устройство последнего слоя backbone
            device_map = self.model.hf_device_map
            last_layer_device = None
            
            # Сначала ищем явные слои backbone.layers.N
            layer_devices = []
            for key, device in device_map.items():
                if "backbone.layers." in key:
                    try:
                        layer_idx = int(key.split("backbone.layers.")[-1].split(".")[0])
                        layer_devices.append((layer_idx, device))
                    except (ValueError, IndexError):
                        pass
            
            if layer_devices:
                # Сортируем по индексу слоя и берём последний
                layer_devices.sort(key=lambda x: x[0])
                last_device = layer_devices[-1][1]
                return torch.device(last_device)
            
            # Если не нашли, пробуем lm_head или model.layers
            for key in ["lm_head", "model.layers"]:
                for map_key, device in device_map.items():
                    if key in map_key:
                        return torch.device(device)
            
            # Fallback: первое устройство из device_map
            first_device = next(iter(device_map.values()))
            return torch.device(first_device)
        
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _generate_random_patterns(self, num: int) -> List[EpisodicMemory]:
        # Qwen3.5: hidden_size может быть в text_config
        hidden_size = getattr(self.model.config, 'hidden_size', None) or getattr(self.model.config.text_config, 'hidden_size', 2048)
        device = self._get_model_device()

        memories = []
        for i in range(num):
            seq_len = 32 + (i % 64)
            inputs = torch.randn(seq_len, hidden_size, device=device)
            outputs = torch.randn(seq_len, hidden_size, device=device)
            memory = EpisodicMemory(
                inputs=inputs,
                outputs=outputs,
                layer_idx=i % 12,
                timestamp=i,
                priority=0.5,
            )
            memories.append(memory)
        return memories

    def _generate_model_based_patterns(
        self,
        num: int,
        pattern_type: str,
    ) -> List[EpisodicMemory]:
        if self.model is None or self.tokenizer is None:
            return []

        devices_used = set()
        for name, param in self.model.named_parameters():
            if param.device.type == "cuda":
                devices_used.add(param.device.index)

        if len(devices_used) > 1:
            print(
                f"  Model spans multiple GPUs ({devices_used}), using multi-GPU inference..."
            )

        memories = []
        prompt_templates = [
            "The concept of",
            "Understanding",
            "Learning about",
            "The fundamental principles of",
            "Exploring the nature of",
        ]

        device = self._get_model_device()
        # Qwen3.5: hidden_size может быть в text_config
        hidden_size = getattr(self.model.config, 'hidden_size', None) or getattr(self.model.config.text_config, 'hidden_size', 2048)

        try:
            for i in range(min(num, 50)):
                prompt = prompt_templates[i % len(prompt_templates)]

                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    max_length=32,
                    truncation=True,
                )

                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self.model(**inputs, output_hidden_states=True)
                    # hidden_states уже на правильном устройстве (последний слой),
                    # сразу копируем на CPU чтобы избежать конфликтов устройств
                    hidden_state = outputs.hidden_states[-1][0].cpu()

                    memory = EpisodicMemory(
                        inputs=hidden_state,
                        outputs=hidden_state,
                        layer_idx=i % 12,
                        timestamp=i,
                        priority=0.8,
                    )
                    memories.append(memory)

        except Exception as e:
            import traceback

            print(f"  Warning: Model-based generation failed: {e}")
            print(f"  Full traceback:")
            traceback.print_exc()
            log(f"Model-based generation FAILED: {e}", "ERROR")
            print(f"  Falling back to random patterns")
            log("Falling back to random patterns", "WARN")
            for i in range(num):
                seq_len = 32 + (i % 64)
                inputs = torch.randn(seq_len, hidden_size, device=device)
                outputs = torch.randn(seq_len, hidden_size, device=device)
                memory = EpisodicMemory(
                    inputs=inputs,
                    outputs=outputs,
                    layer_idx=i % 12,
                    timestamp=i,
                    priority=0.5,
                )
                memories.append(memory)

        return memories

    def awaken(
        self,
        sleep_cycles: int = 3,
        nrem_steps: int = 50,
        rem_steps: int = 25,
    ) -> "SomnolentBirth":
        print("\n" + "=" * 60)
        print("AWAKENING PHASE: First sleep cycle")
        print("=" * 60)
        log("=" * 60)
        log("AWAKENING PHASE START")
        log("=" * 60)

        self.embryo_config.sleep_cycles = sleep_cycles
        self.embryo_config.nrem_steps = nrem_steps
        self.embryo_config.rem_steps = rem_steps

        if self.episodic_buffer is None:
            print("Warning: No episodic buffer found, initializing empty buffer")
            episodic_config = EpisodicBufferConfig(max_capacity=1000)
            self.episodic_buffer = EpisodicBuffer(config=episodic_config)

        sleep_config = SleepConfig(
            nrem_duration=nrem_steps,
            rem_duration=rem_steps,
            deep_sleep_duration=self.embryo_config.deep_sleep_steps,
            replay_batch_size=32,
            replay_ratio=0.5,
            n_replay_steps=10,
        )

        self.sleep_engine = SleepEngine(
            model=self.model,
            config=sleep_config,
            episodic_buffer=self.episodic_buffer,
        )

        # Создаем CSQN optimizer для replay
        # Только LoRA параметры, base модель frozen
        lora_params = [p for p in self.model.parameters() if p.requires_grad]
        base_params = []  # Не передаем base параметры для экономии памяти

        print(f"  LoRA параметров: {len(lora_params)}")
        print(f"  Base параметров (frozen): {len(base_params)}")

        # Распределяем память между GPU:
        # - GPU 0 (5090, 32GB): модель + градиенты
        # - GPU 1 (3060, 12GB): L-BFGS история + Fisher
        history_device = self.embryo_config.history_device
        history_size = 3

        if torch.cuda.is_available():
            # Очищаем кэш перед проверкой памяти
            torch.cuda.empty_cache()

            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                total_gb = props.total_memory / 1024**3
                allocated_gb = torch.cuda.memory_allocated(i) / 1024**3
                reserved_gb = torch.cuda.memory_reserved(i) / 1024**3
                free_gb = total_gb - reserved_gb
                print(
                    f"  GPU {i} ({props.name}): {allocated_gb:.1f}GB alloc, {reserved_gb:.1f}GB reserved, {free_gb:.1f}GB free"
                )

            # Проверяем, что на GPU 1 есть место для истории (~6GB на history_size=3)
            try:
                gpu1_free = (
                    torch.cuda.mem_get_info(1)[0] / 1024**3
                    if torch.cuda.device_count() > 1
                    else 0
                )
                if gpu1_free < 6:
                    print(
                        f"  GPU 1: только {gpu1_free:.1f}GB свободно, используем CPU для истории"
                    )
                    history_device = "cpu"
                else:
                    print(f"  >>> L-BFGS история на GPU 1 ({gpu1_free:.1f}GB свободно)")
            except:
                print(f"  GPU 1 недоступен, используем CPU для истории")
                history_device = "cpu"

        print(
            f"Using {history_device} for L-BFGS history (history_size={history_size})"
        )

        optimizer = CSQNOptimizer(
            lora_params=lora_params,
            base_model_params=base_params,
            device=self.model.device,
            history_device=history_device,
            history_size=history_size,
            ewc_lambda=0.0,  # Отключаем EWC для экономии памяти
            verbose=True,
        )
        optimizer.set_model(self.model)
        self.sleep_engine.optimizer = optimizer

        print(f"Running {sleep_cycles} sleep cycles...")
        for cycle in range(sleep_cycles):
            print(f"\nSleep cycle {cycle + 1}/{sleep_cycles}")
            self.sleep_engine.run_full_sleep_cycle()

        print(f"\nAwakening phase complete!")
        print(f"  Sleep cycles: {sleep_cycles}")
        print(f"  NREM steps: {nrem_steps}")
        print(f"  REM steps: {rem_steps}")

        return self

    def get_model(self) -> nn.Module:
        return self.model

    def get_adapter(self) -> Qwen35Adapter:
        return self.adapter

    def save_born_adapter(self, path: str) -> None:
        if self.adapter is None:
            raise ValueError("No adapter to save. Run genetic_phase first.")

        state = self.adapter.get_adapter_state()
        torch.save(state, path)
        print(f"Adapter saved to: {path}")

    def load_born_adapter(self, path: str) -> None:
        if self.adapter is None:
            raise ValueError("No adapter to load into. Run genetic_phase first.")

        state = torch.load(path, map_location="cpu")
        self.adapter.load_adapter_state(state)
        print(f"Adapter loaded from: {path}")
