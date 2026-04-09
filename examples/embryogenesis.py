#!/usr/bin/env python3
"""
Embryogenesis — рождение модели с multi-GPU поддержкой

Использование:
    source /root/.venv/bin/activate
    python -m examples.embryogenesis --config config.embryogenesis.yaml

Конфигурация:
    config.embryogenesis.yaml использует device_map="auto" для multi-GPU
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = str(Path(__file__).parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Применяем патч для multi-GPU поддержки
from patches.multi_gpu_fix import patch_hybrid_cache
patch_hybrid_cache()

os.environ["SOMNOLENT_LOG"] = os.environ.get(
    "SOMNOLENT_LOG",
    f"{PROJECT_ROOT}/output/embryogenesis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
)

from utils.config import SomnolentConfig
from core.birth import SomnolentBirth, log
import torch

def check_gpu_memory():
    """Проверка доступных GPU."""
    if not torch.cuda.is_available():
        print("❌ CUDA не доступен")
        return False
    
    num_gpus = torch.cuda.device_count()
    print(f"Доступно GPU: {num_gpus}")
    
    for i in range(num_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        total_mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"  GPU {i}: {gpu_name} ({total_mem:.1f} GB)")
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Embryogenesis: Single GPU")
    parser.add_argument(
        "--config",
        type=str,
        default="config.embryogenesis.yaml",
        help="Path to embryogenesis config file",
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
    args = parser.parse_args()

    print("=" * 60)
    print("EMBRYOGENESIS: Multi-GPU Mode")
    print("=" * 60)
    
    # Проверка GPU
    check_gpu_memory()
    
    # Загрузка конфига
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ Config file not found: {args.config}")
        sys.exit(1)
    
    print(f"\nЗагрузка конфига: {args.config}")
    config = SomnolentConfig.from_yaml(args.config)
    
    # Принудительно устанавливаем single-GPU режим
    config.device_map = "cuda:0"
    print(f"device_map установлен в: {config.device_map}")
    
    print("\n" + "=" * 60)
    print("Запуск SomnolentBirth...")
    print("=" * 60)
    
    birth = SomnolentBirth(config)
    
    # Genetic Phase
    if not args.skip_genetic:
        print("\n[1/3] GENETIC PHASE: Loading hereditary knowledge...")
        
        # Получаем parent_models из конфига
        embryo_cfg = config.embryogenesis
        if embryo_cfg is None:
            print("⚠️  Embryogenesis конфиг не найден, используем значения по умолчанию")
            parent_models = ["Qwen/Qwen3.5-4B-Base"]
            lora_init_method = "svd"
        else:
            parent_models = [p.get("path") for p in embryo_cfg.parent_models if p.get("path")]
            if not parent_models:
                parent_models = ["Qwen/Qwen3.5-4B-Base"]
            lora_init_method = embryo_cfg.lora_init_method or "svd"
        
        print(f"Родительские модели: {parent_models}")
        birth.genetic_phase(
            parent_models=parent_models,
            lora_init_method=lora_init_method,
        )
    
    # Synthesis Phase
    if not args.skip_synthesis:
        print("\n[2/3] SYNTHESIS PHASE: Generating innate patterns...")
        embryo_cfg = config.embryogenesis
        birth.synthesis_phase(
            num_synthetic_memories=embryo_cfg.num_synthetic_memories if embryo_cfg else 1000,
            dmn_temperature=embryo_cfg.dmn_temperature if embryo_cfg else 1.5,
            memory_types=embryo_cfg.memory_types if embryo_cfg else ["pattern_completion", "association_chains"],
        )
    
    # Awakening Phase
    if not args.skip_awakening:
        print("\n[3/3] AWAKENING PHASE: First sleep cycle...")
        embryo_cfg = config.embryogenesis
        birth.awaken(
            sleep_cycles=embryo_cfg.sleep_cycles if embryo_cfg else 3,
            nrem_steps=embryo_cfg.nrem_steps if embryo_cfg else 50,
            rem_steps=embryo_cfg.rem_steps if embryo_cfg else 25,
        )
    
    # Сохранение
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\nСохранение адаптера в {args.output}...")
    birth.save_born_adapter(args.output)
    
    print("\n" + "=" * 60)
    print("✅ MODEL BORN SUCCESSFULLY!")
    print("=" * 60)
    print(f"Адаптер сохранен: {args.output}")

if __name__ == "__main__":
    main()
