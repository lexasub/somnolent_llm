#!/usr/bin/env python3
"""
Пример обучения SomnolentLLM на локальной модели Qwen3.5.

Использование:
    python -m examples.train_local \
        --model_path /path/to/Qwen3.5-2B \
        --data_path /path/to/data \
        --output_dir ./output

Или через переменную окружения:
    export QWEN_MODEL_PATH=/path/to/Qwen3.5-2B
    python -m examples.train_local
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_scheduler

# Добавляем родительскую директорию в path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from utils.config import SomnolentConfig
from core.somnolent_llm import SomnolentLLM
from core.sleep_engine import SleepEngine, SleepConfig
from core.fatigue_monitor import FatigueMonitor, FatigueConfig
from memory.episodic_buffer import EpisodicBuffer, EpisodicBufferConfig


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Конфигурация обучения."""
    
    # Данные
    data_path: str = ""
    max_seq_length: int = 4096
    train_batch_size: int = 4
    eval_batch_size: int = 8
    
    # Обучение
    num_epochs: int = 3
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    
    # Somnolent параметры
    sleep_every_n_steps: int = 100  # Запускать сон каждые N шагов
    enable_fatigue_monitoring: bool = True
    fatigue_threshold: float = 0.7
    
    # Сохранение
    output_dir: str = "./output"
    save_every_n_steps: int = 500
    logging_steps: int = 10
    
    # Разное
    seed: int = 42
    bf16: bool = True
    fp16: bool = False


class DummyDataset(Dataset):
    """Пример датасета для демонстрации."""
    
    def __init__(self, tokenizer, max_length: int = 4096, size: int = 1000):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.size = size
        
        # Пример данных (в реальности загружается из файла)
        self.samples = [
            "Это пример текста для обучения модели. " * 50
            for _ in range(size)
        ]
    
    def __len__(self) -> int:
        return self.size
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.samples[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": encoding["input_ids"].squeeze(0).clone(),
        }


def parse_args() -> argparse.Namespace:
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Обучение SomnolentLLM на локальной модели"
    )
    
    # Модель
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.environ.get("QWEN_MODEL_PATH", ""),
        help="Путь к локальной модели Qwen3.5",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=None,
        help="Путь к YAML конфигурации",
    )
    
    # Данные
    parser.add_argument(
        "--data_path",
        type=str,
        default="",
        help="Путь к данным для обучения",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=4096,
        help="Максимальная длина последовательности",
    )
    
    # Обучение
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Количество эпох обучения",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Размер батча",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Накопление градиентов",
    )
    
    # Somnolent параметры
    parser.add_argument(
        "--sleep_every_n_steps",
        type=int,
        default=100,
        help="Запускать сон каждые N шагов",
    )
    parser.add_argument(
        "--fatigue_threshold",
        type=float,
        default=0.7,
        help="Порог усталости для сна",
    )
    parser.add_argument(
        "--disable_fatigue_monitoring",
        action="store_true",
        help="Отключить мониторинг усталости",
    )
    
    # Вывод
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Директория для сохранения результатов",
    )
    parser.add_argument(
        "--save_every_n_steps",
        type=int,
        default=500,
        help="Сохранять каждые N шагов",
    )
    
    # Разное
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Подробный вывод",
    )
    
    return parser.parse_args()


def setup_training(training_config: TrainingConfig) -> None:
    """Настройка обучения."""
    torch.manual_seed(training_config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_config.seed)


def create_training_components(
    model: SomnolentLLM,
    training_config: TrainingConfig,
) -> tuple:
    """
    Создание компонентов для обучения.
    
    Returns:
        tuple: (optimizer, scheduler, sleep_engine, fatigue_monitor)
    """
    # Получение обучаемых параметров (LoRA адаптер)
    adapter = model.adapter
    
    # Параметры LoRA
    lora_params = []
    for module in adapter.active_adapters.values():
        lora_params.extend([
            {"params": module.lora_A, "lr": training_config.learning_rate},
            {"params": module.lora_B, "lr": training_config.learning_rate},
        ])
    
    # Оптимизатор
    optimizer = torch.optim.AdamW(
        lora_params,
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        betas=(0.9, 0.999),
    )
    
    # Scheduler (будет инициализирован после создания DataLoader)
    scheduler = None
    
    # Sleep Engine
    sleep_config = SleepConfig(
        nrem_duration=50,
        rem_duration=25,
        deep_sleep_duration=10,
        replay_ratio=0.1,
    )
    
    sleep_engine = SleepEngine(
        config=sleep_config,
        episodic_buffer=model.episodic_buffer,
        adapter=adapter,
        model=model.model,
        verbose=training_config.verbose,
    )
    
    # Fatigue Monitor
    fatigue_config = FatigueConfig(
        fatigue_threshold=training_config.fatigue_threshold,
    )
    
    fatigue_monitor = FatigueMonitor(
        config=fatigue_config,
        verbose=training_config.verbose,
    )
    
    return optimizer, scheduler, sleep_engine, fatigue_monitor


def train_step(
    batch: Dict[str, torch.Tensor],
    model: SomnolentLLM,
    optimizer: torch.optim.Optimizer,
    sleep_engine: SleepEngine,
    fatigue_monitor: FatigueMonitor,
    global_step: int,
    training_config: TrainingConfig,
) -> Dict[str, float]:
    """
    Один шаг обучения.
    
    Returns:
        Dict[str, float]: Метрики шага.
    """
    model.model.train()
    
    # Перемещение на устройство
    input_ids = batch["input_ids"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)
    labels = batch["labels"].to(model.device)
    
    # Forward pass
    output = model.forward(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    
    loss = output["loss"]
    
    # Backward pass
    loss.backward()
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(
        model.adapter.active_adapters.values(),
        training_config.max_grad_norm,
    )
    
    # Update весов
    optimizer.step()
    optimizer.zero_grad()
    
    # Обновление fatigue monitor
    seq_length = input_ids.shape[1]
    num_tokens = (input_ids != model.tokenizer.pad_token_id).sum().item()
    fatigue_monitor.on_forward_pass(
        num_tokens=num_tokens,
        sequence_length=seq_length,
    )
    
    # Сохранение в эпизодический буфер
    if "hidden_states" in output:
        model.episodic_buffer.store(
            inputs=input_ids,
            outputs=output["hidden_states"],
            layer_idx=0,
            priority=1.0 - fatigue_monitor.get_fatigue_level(),
        )
    
    # Проверка необходимости сна
    if (
        training_config.enable_fatigue_monitoring and
        fatigue_monitor.should_sleep() and
        global_step % training_config.sleep_every_n_steps == 0
    ):
        logger.info("Запуск цикла сна...")
        fatigue_monitor.on_sleep_start()
        sleep_engine.run_full_sleep_cycle()
        fatigue_monitor.on_sleep_end(sleep_duration=1.0)
    
    return {"loss": loss.item()}


def main() -> None:
    """Основная функция обучения."""
    args = parse_args()
    
    # Создание конфигурации
    if args.config_path:
        config = SomnolentConfig.from_yaml(args.config_path)
    else:
        config = SomnolentConfig(
            model_path=args.model_path if args.model_path else None,
        )
    
    # Создание конфигурации обучения
    training_config = TrainingConfig(
        data_path=args.data_path,
        max_seq_length=args.max_seq_length,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        sleep_every_n_steps=args.sleep_every_n_steps,
        fatigue_threshold=args.fatigue_threshold,
        enable_fatigue_monitoring=not args.disable_fatigue_monitoring,
        output_dir=args.output_dir,
        save_every_n_steps=args.save_every_n_steps,
        seed=args.seed,
        bf16=config.torch_dtype == "bf16",
    )
    
    # Создание директории вывода
    output_dir = Path(training_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Сохранение конфигурации
    config.to_yaml(output_dir / "config.yaml")
    
    # Setup
    setup_training(training_config)
    
    logger.info("=" * 60)
    logger.info("SomnolentLLM Training")
    logger.info("=" * 60)
    logger.info(f"Model path: {config.model_path}")
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    # Инициализация модели
    model = SomnolentLLM(config=config, verbose=args.verbose)
    model.load_model()
    model.load_tokenizer()
    model.init_adapter()
    model.init_buffers()
    
    # Создание датасета
    logger.info("Создание датасета...")
    train_dataset = DummyDataset(
        tokenizer=model.tokenizer,
        max_length=training_config.max_seq_length,
        size=1000,  # Для демонстрации
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    
    # Создание компонентов обучения
    optimizer, scheduler, sleep_engine, fatigue_monitor = create_training_components(
        model, training_config
    )
    
    # Инициализация scheduler
    total_steps = len(train_loader) * training_config.num_epochs
    warmup_steps = int(total_steps * training_config.warmup_ratio)
    
    scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    
    # Цикл обучения
    global_step = 0
    best_loss = float("inf")
    
    logger.info(f"Начало обучения: {total_steps} шагов, {training_config.num_epochs} эпох")
    
    for epoch in range(training_config.num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{training_config.num_epochs}")
        
        epoch_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            # Training step
            metrics = train_step(
                batch=batch,
                model=model,
                optimizer=optimizer,
                sleep_engine=sleep_engine,
                fatigue_monitor=fatigue_monitor,
                global_step=global_step,
                training_config=training_config,
            )
            
            # Update scheduler
            scheduler.step()
            
            # Обновление метрик
            epoch_loss += metrics["loss"]
            num_batches += 1
            global_step += 1
            
            # Логирование
            if global_step % training_config.logging_steps == 0:
                avg_loss = epoch_loss / num_batches
                logger.info(
                    f"Step {global_step}: loss={metrics['loss']:.4f}, "
                    f"avg_loss={avg_loss:.4f}, "
                    f"fatigue={fatigue_monitor.get_fatigue_level():.3f}"
                )
            
            # Сохранение
            if global_step % training_config.save_every_n_steps == 0:
                save_path = output_dir / f"checkpoint_step_{global_step}"
                save_path.mkdir(parents=True, exist_ok=True)
                
                model.save_adapter(str(save_path / "adapter.pt"))
                logger.info(f"Сохранен чекпоинт в {save_path}")
                
                # Сохранение best модели
                if metrics["loss"] < best_loss:
                    best_loss = metrics["loss"]
                    best_path = output_dir / "best_model"
                    best_path.mkdir(parents=True, exist_ok=True)
                    model.save_adapter(str(best_path / "adapter.pt"))
                    logger.info(f"Сохранена лучшая модель в {best_path}")
        
        # Конец эпохи
        avg_epoch_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch + 1} завершена: avg_loss={avg_epoch_loss:.4f}")
        
        # Сохранение эпохи
        epoch_path = output_dir / f"epoch_{epoch + 1}"
        epoch_path.mkdir(parents=True, exist_ok=True)
        model.save_adapter(str(epoch_path / "adapter.pt"))
    
    # Финальное сохранение
    final_path = output_dir / "final_model"
    final_path.mkdir(parents=True, exist_ok=True)
    model.save_adapter(str(final_path / "adapter.pt"))
    
    # Вывод статистики
    logger.info("\n" + "=" * 60)
    logger.info("Обучение завершено")
    logger.info("=" * 60)
    
    fatigue_monitor.print_summary()
    sleep_engine.print_sleep_summary()
    
    # Сохранение финальной конфигурации
    config.to_yaml(output_dir / "final_config.yaml")
    
    logger.info(f"Результаты сохранены в: {output_dir}")


if __name__ == "__main__":
    main()
