#!/usr/bin/env python3
"""
Example: Embryogenesis - Model Birth

Поддержка Qwen3.5-2B + Qwen3.5-4B (SVD transfer)

Usage:
    # Qwen3.5-2B + 4B
    python -m examples.birth_example --config config.qwen35.yaml

    # С логированием
    python -m examples.birth_example --config config.qwen35.yaml --log /path/to/log.txt
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

# Добавляем корень проекта в PYTHONPATH
PROJECT_ROOT = str(Path(__file__).parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ["SOMNOLENT_LOG"] = os.environ.get(
    "SOMNOLENT_LOG",
    f"{PROJECT_ROOT}/output/embryogenesis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
)

# Импорты от корня проекта
from utils.config import SomnolentConfig
from core.birth import SomnolentBirth, log


def main():
    parser = argparse.ArgumentParser(description="Embryogenesis: Model Birth")
    parser.add_argument(
        "--config",
        type=str,
        default="config.qwen35.yaml",
        help="Path to embryogenesis config file (default: config.qwen35.yaml)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./output/born_adapter.pt",
        help="Output path for born adapter",
    )
    parser.add_argument(
        "--skip-genetic", action="store_true", help="Skip genetic phase"
    )
    parser.add_argument(
        "--skip-synthesis", action="store_true", help="Skip synthesis phase"
    )
    parser.add_argument(
        "--skip-awakening", action="store_true", help="Skip awakening phase"
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Log file path (default: output/embryogenesis_TIMESTAMP.log)",
    )
    args = parser.parse_args()

    if args.log:
        os.environ["SOMNOLENT_LOG"] = args.log

    log(f"Embryogenesis started. Log file: {os.environ.get('SOMNOLENT_LOG')}")
    log(f"Config: {args.config}")
    log(f"Output: {args.output}")

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {args.config}")
        print("Available configs:")
        print("  - config.qwen35.yaml (Qwen3.5-2B + Qwen3.5-4B)")
        sys.exit(1)

    config = SomnolentConfig.from_yaml(args.config)

    # Извлекаем настройки embryogenesis из конфига
    embryo_config = config.embryogenesis if hasattr(config, 'embryogenesis') else None
    
    parent_models = []
    if embryo_config and hasattr(embryo_config, 'parent_models'):
        parent_models = [p.get('path') for p in embryo_config.parent_models if 'path' in p]

    print("=" * 60)
    print("EMBRYOGENESIS: Model Birth")
    print("=" * 60)
    print(f"Base model:  {config.model_path}")
    print(f"Parent:      {parent_models[0] if parent_models else 'None'}")
    print(f"LoRA rank:   {config.lora_config.get('r', 32)}")
    print(f"SVD init:    {config.lora_config.get('init_method', 'svd')}")
    print()

    birth = SomnolentBirth(config)

    if not args.skip_genetic:
        print("\n[1/3] GENETIC PHASE: Loading hereditary knowledge...")
        
        svd_rank = None
        if embryo_config and hasattr(embryo_config, 'svd_rank'):
            svd_rank = embryo_config.svd_rank
        
        birth.genetic_phase(
            parent_models=parent_models,
            lora_init_method=config.lora_config.get('init_method', 'svd'),
            svd_rank=svd_rank,
        )

    if not args.skip_synthesis:
        print("\n[2/3] SYNTHESIS PHASE: Generating innate patterns...")
        
        num_memories = 1000
        dmn_temp = 1.5
        memory_types = ["pattern_completion", "association_chains"]
        
        if embryo_config:
            num_memories = getattr(embryo_config, 'num_synthetic_memories', num_memories)
            dmn_temp = getattr(embryo_config, 'dmn_temperature', dmn_temp)
            memory_types = getattr(embryo_config, 'memory_types', memory_types)
        
        birth.synthesis_phase(
            num_synthetic_memories=num_memories,
            dmn_temperature=dmn_temp,
            memory_types=memory_types,
        )

    if not args.skip_awakening:
        print("\n[3/3] AWAKENING PHASE: First sleep cycle...")
        
        sleep_cycles = 3
        nrem_steps = 50
        rem_steps = 25
        
        if embryo_config:
            sleep_cycles = getattr(embryo_config, 'sleep_cycles', sleep_cycles)
            nrem_steps = getattr(embryo_config, 'nrem_steps', nrem_steps)
            rem_steps = getattr(embryo_config, 'rem_steps', rem_steps)
        
        birth.awaken(
            sleep_cycles=sleep_cycles,
            nrem_steps=nrem_steps,
            rem_steps=rem_steps,
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving adapter to {args.output}...")
    birth.save_born_adapter(args.output)

    print("\n" + "=" * 60)
    print("✅ MODEL BORN SUCCESSFULLY!")
    print("=" * 60)
    print(f"Adapter saved to: {args.output}")
    print("\nThe model is now ready for fine-tuning!")


if __name__ == "__main__":
    main()
