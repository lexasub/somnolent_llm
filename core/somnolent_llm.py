"""
Основной класс SomnolentLLM для Qwen3.5 (2B/4B).

Загрузка локальной модели, поддержка гибридной архитектуры,
интеграция с адаптерами и буферами памяти.
"""

import sys
from pathlib import Path
project_root = str(Path(__file__).parent.parent.resolve())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    PreTrainedModel,
    PreTrainedTokenizer,
    BitsAndBytesConfig,
)

from utils.config import SomnolentConfig
from utils.device_utils import (
    DeviceManager,
    get_device_manager,
    create_optimal_device_map,
)
from adapters.qwen35_adapter import Qwen35Adapter, Qwen35Config
from adapters.base_adapter import LoRALinear
from memory.episodic_buffer import EpisodicBuffer, EpisodicBufferConfig


logger = logging.getLogger(__name__)


@dataclass
class GenerationOutput:
    """Результат генерации."""

    text: str
    tokens: List[int]
    logprobs: Optional[List[float]] = None
    finish_reason: str = "stop"

    def __len__(self) -> int:
        return len(self.tokens)


class SomnolentLLM:
    """
    SomnolentLLM для Qwen3.5 (2B/4B) с гибридной архитектурой.

    Особенности:
    - Загрузка модели из локального пути
    - Гибридная архитектура: Transformer с LoRA
    - Episodic Buffer для памяти
    - Поддержка 256K контекста
    - Автоматическое распределение по GPU (V100/3060/5090)

    Example:
        >>> config = SomnolentConfig.from_yaml("config.yaml")
        >>> model = SomnolentLLM(config)
        >>> output = model.generate("Привет, как дела?")
        >>> print(output.text)
    """

    def __init__(
        self,
        config: Optional[SomnolentConfig] = None,
        model_path: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        """
        Инициализация SomnolentLLM.

        Args:
            config: Конфигурация модели.
            model_path: Путь к модели (переопределяет config.model_path).
            verbose: Выводить ли отладочную информацию.

        Raises:
            FileNotFoundError: Если модель не найдена.
            ValueError: Если некорректная конфигурация.
        """
        self.verbose = verbose

        # Конфигурация
        if config is None:
            config = SomnolentConfig()

        if model_path is not None:
            config.model_path = model_path

        self.config = config

        # Валидация пути к модели (вызывает FileNotFoundError если не существует)
        self._validate_model_path()

        # Менеджер устройств
        self.device_manager = get_device_manager(verbose=verbose)

        # Автоматический выбор dtype если не указан
        if config.torch_dtype == "auto":
            config.torch_dtype = self.device_manager.get_optimal_dtype()
            if verbose:
                print(f"Автоматически выбран dtype: {config.torch_dtype}")

        # Компоненты (ленивая инициализация)
        self._model: Optional[PreTrainedModel] = None
        self._tokenizer: Optional[PreTrainedTokenizer] = None
        self._adapter: Optional[Qwen35Adapter] = None
        self._episodic_buffer: Optional[EpisodicBuffer] = None

        if verbose:
            print("=" * 60)
            print("SomnolentLLM инициализирован")
            print(f"Модель: {config.model_path}")
            print(f"Контекст: {config.max_position_embeddings} токенов")
            print(f"Dtype: {config.torch_dtype}")
            print("=" * 60)

    def _validate_model_path(self) -> None:
        """Проверка существования пути к модели."""
        path = Path(self.config.model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Модель не найдена по пути: {self.config.model_path}\n"
                f"Укажите правильный путь через:\n"
                f"  - Переменную окружения QWEN_MODEL_PATH\n"
                f"  - Параметр model_path при создании SomnolentConfig\n"
                f"  - YAML конфигурационный файл"
            )

    @property
    def model(self) -> PreTrainedModel:
        """Получение модели (ленивая загрузка)."""
        if self._model is None:
            self.load_model()
        return self._model  # type: ignore

    @property
    def tokenizer(self) -> PreTrainedTokenizer:
        """Получение токенизатора (ленивая загрузка)."""
        if self._tokenizer is None:
            self.load_tokenizer()
        return self._tokenizer  # type: ignore

    @property
    def adapter(self) -> Qwen35Adapter:
        """Получение адаптера."""
        if self._adapter is None:
            raise RuntimeError("Адаптер не инициализирован. Вызовите init_adapter().")
        return self._adapter

    @property
    def episodic_buffer(self) -> EpisodicBuffer:
        """Получение эпизодического буфера."""
        if self._episodic_buffer is None:
            raise RuntimeError(
                "Эпизодический буфер не инициализирован. Вызовите init_buffers()."
            )
        return self._episodic_buffer

    @property
    def device(self) -> torch.device:
        """Получение устройства модели."""
        if self._model is not None:
            return next(self._model.parameters()).device
        return torch.device("cpu")

    def load_model(self) -> None:
        """
        Загрузка модели из локального пути.

        Raises:
            FileNotFoundError: Если файлы модели не найдены.
            RuntimeError: Если ошибка загрузки.
        """
        if self.verbose:
            print(f"\nЗагрузка модели из: {self.config.model_path}")

        try:
            # Получение torch dtype
            torch_dtype = self.config.get_torch_dtype()

            # Конфигурация модели
            model_config = AutoConfig.from_pretrained(
                self.config.model_path,
                trust_remote_code=self.config.trust_remote_code,
                local_files_only=True,  # Не качать ничего
            )

            # Обновление конфигурации для 256K контекста
            if hasattr(model_config, "max_position_embeddings"):
                model_config.max_position_embeddings = (
                    self.config.max_position_embeddings
                )

            if self.verbose:
                print(f"  Конфигурация загружена: {type(model_config).__name__}")
                # Qwen3.5: hidden_size может быть в text_config
                hidden_size = getattr(model_config, 'hidden_size', None) or getattr(model_config.text_config, 'hidden_size', 2048)
                num_layers = getattr(model_config, 'num_hidden_layers', None) or getattr(model_config.text_config, 'num_hidden_layers', 24)
                print(f"  Скрытый размер: {hidden_size}")
                print(f"  Количество слоев: {num_layers}")

            if self.config.device_map in ("gpu0_first", "prefer_5090", "auto"):
                torch.cuda.set_device(0)
                if self.verbose:
                    print(f"  Loading to CPU first, then moving to cuda:0...")
                # Load without device_map to avoid accelerate hooks issues
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.config.model_path,
                    config=model_config,
                    torch_dtype=torch_dtype,
                    device_map="cpu",
                    trust_remote_code=self.config.trust_remote_code,
                    low_cpu_mem_usage=True,
                )
                # Then move to cuda:0
                self._model = self._model.to("cuda:0")
                if self.verbose:
                    print(f"  Model moved to cuda:0")
            else:
                device_map = self.config.device_map
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.config.model_path,
                    config=model_config,
                    torch_dtype=torch_dtype,
                    device_map=device_map,
                    trust_remote_code=self.config.trust_remote_code,
                    low_cpu_mem_usage=True,
                )

            if self.verbose:
                print(f"  Модель загружена на устройство: {self.device}")

                # Подсчет параметров
                total_params = sum(p.numel() for p in self._model.parameters())
                trainable_params = sum(
                    p.numel() for p in self._model.parameters() if p.requires_grad
                )
                print(f"  Всего параметров: {total_params:,}")
                print(f"  Обучаемых параметров: {trainable_params:,}")

        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Файлы модели не найдены в: {self.config.model_path}\nОшибка: {e}"
            )
        except Exception as e:
            raise RuntimeError(f"Ошибка загрузки модели: {e}")

    def load_tokenizer(self) -> None:
        """
        Загрузка токенизатора.

        Raises:
            RuntimeError: Если ошибка загрузки токенизатора.
        """
        if self.verbose:
            print(f"\nЗагрузка токенизатора из: {self.config.model_path}")

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_path,
                trust_remote_code=self.config.trust_remote_code,
                padding_side="left",
            )

            # Установка pad_token если не определен
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            if self.verbose:
                print(f"  Токенизатор загружен: {type(self._tokenizer).__name__}")
                print(f"  Vocabulary size: {len(self._tokenizer)}")

        except Exception as e:
            raise RuntimeError(f"Ошибка загрузки токенизатора: {e}")

    def init_adapter(self) -> Qwen35Adapter:
        """
        Инициализация LoRA адаптера для Transformer слоев.

        Returns:
            Qwen35Adapter: Инициализированный адаптер.
        """
        if self._model is None:
            self.load_model()

        adapter_config = Qwen35Config(
            r=self.config.lora_config["r"],
            lora_alpha=self.config.lora_config["lora_alpha"],
            lora_dropout=self.config.lora_config["lora_dropout"],
            target_modules=self.config.lora_config["target_modules"],
            transformer_layer_indices=self.config.transformer_layer_indices,
        )

        self._adapter = Qwen35Adapter(
            config=adapter_config,
            model=self._model,
            verbose=self.verbose,
        )

        # Применение адаптера к модели
        if self.verbose:
            print("\nПрименение адаптера к модели...")

        # Применение LoRA к слоям модели
        self._apply_lora_to_model()

        if self.verbose:
            self._adapter.print_architecture_summary()

        return self._adapter

    def _apply_lora_to_model(self) -> None:
        """
        Применение LoRA адаптера к слоям модели.

        Рекурсивно проходит по модулям модели и заменяет nn.Linear слои
        с именами, содержащими target_modules, на LoRALinear.
        """
        if self._model is None or self._adapter is None:
            return

        target_modules = self.config.lora_config.get("target_modules", [])

        if self.verbose:
            print(f"  Применяю LoRA к модулям: {target_modules}")

        # Рекурсивная функция для замены слоёв
        def replace_linear_with_lora(module: nn.Module, module_name: str) -> None:
            """Замена nn.Linear на LoRALinear для целевых модулей."""
            for name, child in module.named_children():
                full_name = f"{module_name}.{name}" if module_name else name

                # Проверка: является ли слой целевым модулем
                is_target = any(target in name for target in target_modules)

                if isinstance(child, nn.Linear) and is_target:
                    # Замена на LoRALinear
                    lora_layer = LoRALinear(
                        in_features=child.in_features,
                        out_features=child.out_features,
                        r=self.config.lora_config["r"],
                        lora_alpha=self.config.lora_config["lora_alpha"],
                        lora_dropout=self.config.lora_config["lora_dropout"],
                        bias=child.bias is not None,
                        original_linear=child,
                    )
                    setattr(module, name, lora_layer)
                    self._adapter.active_adapters[full_name] = lora_layer

                    if self.verbose:
                        print(f"    LoRA applied: {full_name}")

                elif len(list(child.children())) > 0:
                    # Рекурсивный спуск
                    replace_linear_with_lora(child, full_name)

        # Запуск замены с корневого модуля
        replace_linear_with_lora(self._model, "")

        if self.verbose:
            print(f"  LoRA адаптеров применено: {len(self._adapter.active_adapters)}")

    def init_buffers(self) -> EpisodicBuffer:
        """
        Инициализация эпизодического буфера.

        Returns:
            EpisodicBuffer: Инициализированный буфер.
        """
        # Episodic Buffer
        episodic_config = EpisodicBufferConfig(
            max_capacity=self.config.max_dataset_capacity,  # Из конфига (по умолчанию 10000)
            max_memory_gb=4.0,
            compression_ratio=self.config.memory_compression_ratio,
            device=self.device,
            dtype=self.config.get_torch_dtype(),
        )

        self._episodic_buffer = EpisodicBuffer(
            config=episodic_config,
            verbose=self.verbose,
        )

        return self._episodic_buffer

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
    ) -> GenerationOutput:
        """
        Генерация текста.

        Args:
            prompt: Входной промпт.
            max_new_tokens: Максимальное количество новых токенов.
            temperature: Температура генерации.
            top_p: Top-p sampling.
            top_k: Top-k sampling.
            repetition_penalty: Штраф за повторения.
            do_sample: Использовать сэмплирование.

        Returns:
            GenerationOutput: Результат генерации.
        """
        if self._model is None:
            self.load_model()
        if self._tokenizer is None:
            self.load_tokenizer()

        # Токенизация
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_position_embeddings - max_new_tokens,
        )

        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)

        # Генерация
        generate_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature if do_sample else None,
            "top_p": top_p if do_sample else None,
            "top_k": top_k if do_sample else None,
            "repetition_penalty": repetition_penalty,
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }

        # Удаление None значений
        generate_kwargs = {k: v for k, v in generate_kwargs.items() if v is not None}

        output_ids = self._model.generate(**generate_kwargs)

        # Декодирование
        generated_ids = output_ids[0, input_ids.shape[1] :].tolist()
        generated_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Удаление think токенов Qwen3.5 (<think>...</think>)
        if "<think>" in generated_text and "</think>" in generated_text:
            generated_text = generated_text.split("</think>", 1)[1].strip()
        elif "<think>" in generated_text:
            # Если нет закрывающего тега, удаляем всё до конца think блока
            import re
            generated_text = re.sub(r'<think>.*?</think>', '', generated_text, flags=re.DOTALL).strip()

        return GenerationOutput(
            text=generated_text,
            tokens=generated_ids,
            finish_reason="stop"
            if self._tokenizer.eos_token_id in generated_ids
            else "length",
        )

    @torch.no_grad()
    def encode_and_store(
        self,
        text: str,
        surprise_threshold: float = 0.4,
        store_all_layers: bool = False,
    ) -> Optional[float]:
        """
        Кодирование текста и сохранение активаций в эпизодический буфер.

        Surprise вычисляется через loss (prediction error):
        - Высокий loss = модель не ожидала = surprise высокий
        - Низкий loss = модель знакома с данными = surprise низкий

        Args:
            text: Текст для кодирования.
            surprise_threshold: Порог энтропии для сохранения.
            store_all_layers: Сохранять ли все слои или только Transformer.

        Returns:
            float: Уровень surprise (loss-based), если сохранено, иначе None.
        """
        if self._model is None:
            self.load_model()
        if self._tokenizer is None:
            self.load_tokenizer()
        if self._episodic_buffer is None:
            self.init_buffers()

        # Токенизация
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_position_embeddings,
        )

        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)

        # === LOSS-BASED SURPRISE ===
        # Forward pass с labels для вычисления loss
        # Loss = cross-entropy между predicted и actual next tokens
        outputs = self._model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,  # Predict next token (causal LM)
            output_hidden_states=True,
        )

        # Loss = surprise (модель "удивлена" если не смогла предсказать)
        loss = outputs.loss.item()  # Cross-entropy loss
        
        # Нормализация loss к диапазону 0-1
        # Типичный loss для LLM: 1.0-10.0 (чем выше, тем хуже предсказание)
        surprise = min(1.0, loss / 3.0)  # 3.0 = более чувствительный порог

        # Сохранение если surprise > threshold
        if surprise < surprise_threshold:
            return None

        # Сохранение активаций по слоям
        hidden_states = outputs.hidden_states  # Tuple[len+1][batch, seq, hidden]

        for layer_idx, hidden in enumerate(hidden_states[1:], start=0):
            # Пропуск слоёв если не все сохраняем
            if not store_all_layers and layer_idx not in self.config.transformer_layer_indices:
                continue

            # Сохранение в буфер
            self.episodic_buffer.store(
                inputs=hidden.detach(),
                outputs=hidden.detach(),  # Для автоэнкодера target = input
                layer_idx=layer_idx,
                priority=surprise,
                compress=True,
            )

        return surprise

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        layer_idx: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Прямой проход модели.

        Args:
            input_ids: Входные токены.
            attention_mask: Маска внимания.
            labels: Метки для вычисления loss.
            layer_idx: Индекс слоя для извлечения активаций.

        Returns:
            Dict[str, torch.Tensor]: Выход модели.
        """
        if self._model is None:
            self.load_model()

        output = self._model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=layer_idx is not None,
            output_attentions=False,
        )

        result = {
            "logits": output.logits,
        }

        if labels is not None:
            result["loss"] = output.loss

        if layer_idx is not None and output.hidden_states is not None:
            result["hidden_states"] = output.hidden_states[layer_idx]

        return result

    def save_adapter(self, path: str) -> None:
        """
        Сохранение весов адаптера.

        Args:
            path: Путь для сохранения.
        """
        if self._adapter is None:
            raise RuntimeError("Адаптер не инициализирован")

        adapter_state = self._adapter.get_adapter_state()

        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(adapter_state, save_path)

        if self.verbose:
            print(f"Адаптер сохранен в: {path}")

    def load_adapter(self, path: str) -> None:
        """
        Загрузка весов адаптера.

        Args:
            path: Путь к весам адаптера.
        """
        if self._adapter is None:
            self.init_adapter()

        save_path = Path(path)
        if not save_path.exists():
            raise FileNotFoundError(f"Веса адаптера не найдены: {path}")

        adapter_state = torch.load(save_path, map_location=self.device)
        self._adapter.load_adapter_state(adapter_state)

        if self.verbose:
            print(f"Адаптер загружен из: {path}")

    def save_checkpoint(self, adapter_path: str, buffer_path: str) -> Dict[str, Any]:
        """
        Сохранение чекпоинта (адаптер + буфер).

        Args:
            adapter_path: Путь для сохранения адаптера.
            buffer_path: Путь для сохранения буфера.

        Returns:
            Dict[str, Any]: Информация о сохранении.
        """
        self.save_adapter(adapter_path)

        if self._episodic_buffer is not None:
            self._episodic_buffer.save(buffer_path)

        info = {
            "adapter_path": adapter_path,
            "buffer_path": buffer_path,
            "memories_saved": len(self._episodic_buffer.memories) if self._episodic_buffer else 0,
        }

        if self.verbose:
            print(f"Чекпоинт сохранён: {info}")

        return info

    def load_checkpoint(self, adapter_path: str, buffer_path: str) -> Dict[str, Any]:
        """
        Загрузка чекпоинта (адаптер + буфер).

        Args:
            adapter_path: Путь к адаптеру.
            buffer_path: Путь к буферу.

        Returns:
            Dict[str, Any]: Информация о загрузке.
        """
        self.load_adapter(adapter_path)

        memories_loaded = 0
        if self._episodic_buffer is not None:
            memories_loaded = self._episodic_buffer.load(buffer_path)

        info = {
            "adapter_path": adapter_path,
            "buffer_path": buffer_path,
            "memories_loaded": memories_loaded,
        }

        if self.verbose:
            print(f"Чекпоинт загружен: {info}")

        return info

    def get_model_info(self) -> Dict[str, Any]:
        """
        Получение информации о модели.

        Returns:
            Dict[str, Any]: Информация о модели.
        """
        info = {
            "model_path": self.config.model_path,
            "model_type": "Qwen3.5",
            "context_length": self.config.max_position_embeddings,
            "dtype": self.config.torch_dtype,
            "device": str(self.device),
            "transformer_layers": self.config.transformer_layer_indices,
        }

        if self._model is not None:
            info["total_params"] = sum(p.numel() for p in self._model.parameters())
            info["trainable_params"] = sum(
                p.numel() for p in self._model.parameters() if p.requires_grad
            )

        if self._adapter is not None:
            info["adapter_memory_mb"] = self._adapter.get_memory_footprint() / 1024**2

        if self._episodic_buffer is not None:
            info.update(self._episodic_buffer.get_statistics())

        return info

    def print_summary(self) -> None:
        """Вывод сводки о модели."""
        print("\n" + "=" * 60)
        print("SomnolentLLM Summary")
        print("=" * 60)

        info = self.get_model_info()
        for key, value in info.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            elif isinstance(value, list) and len(value) > 10:
                print(f"  {key}: [{len(value)} items]")
            else:
                print(f"  {key}: {value}")

        print("=" * 60 + "\n")
