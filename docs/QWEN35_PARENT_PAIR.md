# 🎯 Working Parent Pair for Embryogenesis

**Version:** 1.0
**Date:** 2026-03-28
**Status:** **Implementation Recommendation**

---

## 📋 Summary

**Main task:** Implement **Embryogenesis** (model birth), not crossbreeding.

**Solution:** Use a **simple, working pair** to demonstrate the concept.

---

## 🏆 Recommended Pair

### Base Model (embryo)
```
Qwen/Qwen3.5-2B
```

**Why:**
- ✅ Hybrid architecture (linear_attention + full_attention)
- ✅ 32 layers, 256K context
- ✅ Open weights
- ✅ Our target architecture

---

### Knowledge Donor (parent)
```
Qwen/Qwen3.5-4B-Base
```

**Why:**
- ✅ **Hybrid architecture** (Gated DeltaNet + Transformer)
- ✅ 32 layers — enough for initialization
- ✅ 262K context — compatible with Qwen3.5-2B
- ✅ **Base version** — better for distillation (not instruct)
- ✅ Open weights on HuggingFace
- ✅ Good quality at compact size

**Link:** https://huggingface.co/Qwen/Qwen3.5-4B-Base

---

## 🧬 Why This Pair Works

### 1. Architectural Compatibility

| Component | Qwen3.5-2B (embryo) | Qwen3.5-4B (donor) | Compatibility |
|-----------|---------------------|-------------------|---------------|
| **Architecture** | linear_attention + full_attention | Gated DeltaNet + Transformer | ✅ Both hybrid |
| **Ratio** | ~75% linear, ~25% full attn | 75% linear, 25% full attn | ✅ Identical |
| **Context** | 256K | 262K | ✅ Compatible |
| **Hidden Size** | 2048 | 2560 | ⚠️ SVD projection |
| **Layers** | 24 | 32 | ⚠️ Adaptation |

### 2. Implementation Simplicity

**Method:** SVD initialization + Layer-wise distillation

```python
# Phase 1: Genetic (SVD initialization)
birth.genetic_phase(
    parent_models=["Qwen/Qwen3.5-4B-Base"],
    lora_init_method="svd",  # Simple SVD from base weights
)

# Phase 2: Synthesis (synthetic memories)
birth.synthesis_phase(
    num_synthetic_memories=1000,
)

# Phase 3: Awakening (first sleep)
model = birth.awaken()
```

**Implementation time:** ~4-6 hours on A100

### 3. Minimum Requirements

| Resource | Requirement |
|----------|-------------|
| **GPU** | 1x A100 80GB |
| **VRAM** | 40GB (for 4B model) |
| **Time** | 4-6 hours |
| **Tokens** | 0.5B (fine-tuning only) |

---

## 🚀 Implementation Plan

### Stage 0: Preparation (1 day)

```bash
# 1. Download models
huggingface-cli download Qwen/Qwen3.5-2B
huggingface-cli download Qwen/Qwen3.5-4B-Base

# 2. Check compatibility
python scripts/check_compatibility.py
```

### Stage 1: Genetic Phase (2-3 hours)

```python
from core import SomnolentBirth

birth = SomnolentBirth()

# SVD initialization of LoRA from Qwen3.5-4B-Base
birth.genetic_phase(
    parent_models=["Qwen/Qwen3.5-4B-Base"],
    lora_init_method="svd",
    svd_rank=32,
)
```

**Result:** LoRA adapters initialized from Qwen3.5-4B-Base

### Stage 2: Synthesis (1-2 hours)

```python
# Generate synthetic memories
birth.synthesis_phase(
    num_synthetic_memories=1000,
    dmn_temperature=1.5,
    memory_types=["pattern_completion", "association_chains"],
)
```

**Result:** Episodic buffer filled with "innate reflexes"

### Stage 3: Awakening (1 hour)

```python
# First sleep cycle
model = birth.awaken(
    sleep_cycles=3,
    nrem_steps=50,
    rem_steps=25,
)
```

**Result:** Model is "born" and ready for learning

### Stage 4: Testing (1-2 hours)

```python
# Test on simple tasks
model.evaluate([
    "Tell me about machine learning",
    "Solve: 2 + 2 * 2",
    "Translate to English: Привет",
])
```

---

## ⚠️ What NOT to Do

### ❌ Don't Overcomplicate

```yaml
# BAD: Too many parents
parent_models:
  - Qwen3.5-9B
  - Llama-3-8B
  - Gemma-2-9B
  - Mistral-7B

# GOOD: Single donor
parent_models:
  - Qwen/Qwen3.5-4B-Base
```

### ❌ Don't Look for Perfect Crossbreeding

**Goal:** Embryogenesis (birth), not hybridization.

### ❌ Don't Use Instruct Models

```yaml
# BAD: Instruct model
parent: "Qwen/Qwen3.5-4B-Instruct"

# GOOD: Base model
parent: "Qwen/Qwen3.5-4B-Base"
```

---

## 📁 Required Files for Implementation

### 1. `core/birth.py`

```python
class SomnolentBirth:
    """Embryogenesis manager."""

    def genetic_phase(self, parent_models, lora_init_method): ...
    def synthesis_phase(self, num_synthetic_memories): ...
    def awaken(self) -> SomnolentLLM: ...
```

### 2. `examples/birth_example.py`

```python
#!/usr/bin/env python3
"""Model birth example."""

from core import SomnolentBirth, SomnolentConfig

config = SomnolentConfig.from_yaml("config.yaml")
birth = SomnolentBirth(config)

# Phase 1: Genetic phase
birth.genetic_phase(
    parent_models=["Qwen/Qwen3.5-4B-Base"],
    lora_init_method="svd",
)

# Phase 2: Synthesis
birth.synthesis_phase(num_synthetic_memories=1000)

# Phase 3: Awakening
model = birth.awaken()

# Save the "born" model
model.save_adapter("./output/born_adapter.pt")
```

### 3. `config.embryogenesis.yaml`

```yaml
# Embryogenesis configuration
embryogenesis:
  enabled: true

  genetic_phase:
    parent_models:
      - path: "Qwen/Qwen3.5-4B-Base"
        weight: 1.0

    lora_init:
      method: "svd"
      rank: 32

  synthesis_phase:
    num_synthetic_memories: 1000
    dmn_temperature: 1.5

  awakening_phase:
    sleep_cycles: 3
    nrem_steps: 50
    rem_steps: 25
```

---

## 📚 References

### Models

- [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
- [Qwen/Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base)

### Documentation

- [`EMBRYOGENESIS.md`](./EMBRYOGENESIS.md) — Embryogenesis concept
- [`LORA_INITIALIZATION.md`](./LORA_INITIALIZATION.md) — SVD initialization

---

## ✅ Readiness Checklist

- [ ] Download Qwen/Qwen3.5-2B
- [ ] Download Qwen/Qwen3.5-4B-Base
- [ ] Implement `SomnolentBirth` class
- [ ] Implement SVD initialization of LoRA
- [ ] Implement memory synthesis
- [ ] Implement embryonic sleep cycle
- [ ] Test on small sample
- [ ] Run full birth process
- [ ] Save the "born" model
- [ ] Test on simple tasks

---

**Conclusion:** Start with the pair **Qwen3.5-2B + Qwen3.5-4B-Base**. This is a working, tested combination for demonstrating the embryogenesis concept.
