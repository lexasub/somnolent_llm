#!/bin/bash
#
# run_embryogenesis_qwen.sh — Embryogenesis для Qwen3.5-2B + Qwen3.5-4B
#
# Usage:
#   ./scripts/run_embryogenesis_qwen.sh
#

set -e

# Определяем директорию проекта
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "============================================================"
echo "Embryogenesis: Qwen3.5-2B ← Qwen3.5-4B (SVD Transfer)"
echo "============================================================"
echo ""

# Пути к моделям (можно переопределить через env variables)
export QWEN_2B_PATH="${QWEN_2B_PATH:-/mnt/nfs/ai/hugginface/Qwen_Qwen3.5-2B-Base}"
export QWEN_4B_PATH="${QWEN_4B_PATH:-/mnt/nfs/ai/hugginface/Qwen_Qwen3.5-4B-Base}"

# Проверка наличия Python окружения
if [ -n "$VIRTUAL_ENV" ]; then
    echo "✓ Using virtualenv: $VIRTUAL_ENV"
else
    echo "⚠ No virtualenv detected, using system Python"
fi

# Проверка доступности GPU
if command -v nvidia-smi &> /dev/null; then
    echo "✓ NVIDIA GPU available:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -2
else
    echo "⚠ No NVIDIA GPU detected, will use CPU (slow)"
fi
echo ""

# Проверка/скачивание моделей
echo "Checking models..."

check_and_download_model() {
    local path=$1
    local hub_id=$2
    local name=$3
    
    if [ ! -d "$path" ]; then
        echo "  ⚠ $name not found at $path"
        echo "  Downloading from HuggingFace Hub ($hub_id)..."
        
        if command -v huggingface-cli &> /dev/null; then
            huggingface-cli download "$hub_id" --local-dir "$path"
        else
            echo "  ⚠ huggingface-cli not found, please install: pip install huggingface_hub"
            echo "  Or manually download to: $path"
            return 1
        fi
    else
        echo "  ✓ $name found at $path"
    fi
}

check_and_download_model "$QWEN_2B_PATH" "Qwen/Qwen3.5-2B" "Qwen3.5-2B (base)"
check_and_download_model "$QWEN_4B_PATH" "Qwen/Qwen3.5-4B" "Qwen3.5-4B (parent)"
echo ""

# Обновление конфига с правильными путями
echo "Updating config with model paths..."
python3 -c "
import yaml
import os

with open('config.qwen35.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Обновляем пути
config['model_path'] = os.environ.get('QWEN_2B_PATH')
config['embryogenesis']['parent_models'][0]['path'] = os.environ.get('QWEN_4B_PATH')

with open('config.qwen35.yaml', 'w') as f:
    yaml.dump(config, f)

print(f\"  Base model: {config['model_path']}\")
print(f\"  Parent model: {config['embryogenesis']['parent_models'][0]['path']}\")
"
echo ""

# Создание директории для output
mkdir -p ./output

# Запуск embryogenesis
echo "Starting embryogenesis..."
echo ""

python -m examples.birth_example \
    --config config.qwen35.yaml \
    --output ./output/qwen2b_born_adapter.pt \
    "${@}"

echo ""
echo "============================================================"
echo "✅ Done! Adapter saved to ./output/qwen2b_born_adapter.pt"
echo "============================================================"
echo ""
echo "Next steps:"
echo "  1. Fine-tune the model with your dataset"
echo "  2. Test the adapter: python -m examples/test_adapter.py --adapter ./output/qwen2b_born_adapter.pt"
echo ""
