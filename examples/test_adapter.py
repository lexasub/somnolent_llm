#!/usr/bin/env python3
"""
Тестирование LoRA адаптера после эмбриогенеза.

Usage:
    python -m examples.test_adapter --adapter ./output/born_adapter.pt
    python -m examples.test_adapter --adapter ./output/born_adapter.pt --prompt "Расскажи о квантовой физике"
"""

import sys
import argparse
from pathlib import Path

# Добавляем корень проекта в PYTHONPATH
PROJECT_ROOT = str(Path(__file__).parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from utils.config import SomnolentConfig
from core.somnolent_llm import SomnolentLLM


def main():
    parser = argparse.ArgumentParser(description="Test LoRA adapter after embryogenesis")
    parser.add_argument(
        "--adapter",
        type=str,
        default="./output/born_adapter.pt",
        help="Path to born adapter",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Объясни кратко что такое нейронные сети",
        help="Test prompt",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Maximum new tokens to generate",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.qwen35.yaml",
        help="Path to config file",
    )
    args = parser.parse_args()

    # Проверка существования адаптера
    adapter_path = Path(args.adapter)
    if not adapter_path.exists():
        print(f"❌ Адаптер не найден: {args.adapter}")
        print("   Запустите сначала эмбриогенез:")
        print("   python -m examples.birth_example --config config.qwen35.yaml")
        sys.exit(1)

    # Загрузка конфигурации
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ Конфигурация не найдена: {args.config}")
        sys.exit(1)

    print("=" * 60)
    print("Testing LoRA Adapter")
    print("=" * 60)
    print(f"Adapter: {args.adapter}")
    print(f"Config:  {args.config}")
    print(f"Prompt:  {args.prompt}")
    print("=" * 60)

    # Загрузка модели
    print("\n[1/3] Loading model...")
    config = SomnolentConfig.from_yaml(args.config)
    model = SomnolentLLM(config, verbose=True)

    print("\n[2/3] Loading adapter...")
    model.load_adapter(args.adapter)

    print("\n[3/3] Generating response...")
    print("-" * 60)
    
    output = model.generate(
        args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=0.7,
        top_p=0.9,
    )

    print(f"\nPrompt: {args.prompt}")
    print(f"\nResponse:\n{output.text}")
    print("-" * 60)

    # Статистика
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    model.print_summary()
    
    print(f"\n✅ Test complete!")
    print(f"   Generated {len(output.tokens)} tokens")


if __name__ == "__main__":
    main()
