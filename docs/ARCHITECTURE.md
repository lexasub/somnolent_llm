# SomnolentLLM Architecture

**Version:** 1.0
**Date:** 2026-03-28
**Status:** Complete Documentation

---

## 📋 Overview

SomnolentLLM is an adaptive system based on Qwen3.5 with biologically inspired mechanisms:
- **Sleep cycles** (NREM/REM/Deep Sleep) for memory consolidation
- **Fatigue monitoring** (Fatigue Monitor) with homeostatic regulation
- **Manifold-aware training** with geometrically correct gradient accumulation
- **Hybrid architecture** linear_attention + full_attention

---

## 🏗️ Component Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         SomnolentLLM System                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                        CORE MODULES                             │   │
│  │  ┌──────────────────┐  ┌──────────────────┐  ┌───────────────┐ │   │
│  │  │  SomnolentLLM    │  │   SleepEngine    │  │ FatigueMonitor│ │   │
│  │  │  (main class)    │  │  (NREM/REM/Deep) │  │  (fatigue)    │ │   │
│  │  └────────┬─────────┘  └────────┬─────────┘  └───────┬───────┘ │   │
│  │           │                     │                     │         │   │
│  │  ┌────────▼─────────────────────▼─────────────────────▼───────┐ │   │
│  │  │              ManifoldAwareAccumulator                      │ │   │
│  │  │         (geometric gradient accumulation)                  │ │   │
│  │  └────────────────────────────────────────────────────────────┘ │   │
│  │  ┌────────────────────────────────────────────────────────────┐ │   │
│  │  │                  CSQNOptimizer                             │ │   │
│  │  │         (L-BFGS + Fisher masking + EWC)                    │ │   │
│  │  └────────────────────────────────────────────────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                       ADAPTERS MODULES                          │   │
│  │  ┌──────────────────┐  ┌──────────────────────────────────────┐ │   │
│  │  │  BaseAdapter     │  │      Qwen35Adapter                   │ │   │
│  │  │  (interface)     │  │  (hybrid linear+full attention)      │ │   │
│  │  │  - LoRALinear    │  │  - hybrid_override_pattern           │ │   │
│  │  │  - AdapterConfig │  │  - pattern parsing                   │ │   │
│  │  └──────────────────┘  └──────────────────────────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                       MEMORY MODULES                            │   │
│  │  ┌──────────────────┐  ┌──────────────────┐  ┌───────────────┐ │   │
│  │  │ EpisodicBuffer   │  │ (MambaStateBuffer│  │ DMNGenerator  │ │   │
│  │  │ (Transformer)    │  │   not used)      │  │  (dreams/REM) │ │   │
│  │  │ - LRU eviction   │  │                  │  │ - hallucinate │ │   │
│  │  │ - compression    │  │                  │  │ - lucid check │ │   │
│  │  └──────────────────┘  └──────────────────┘  └───────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                        UTILS MODULES                            │   │
│  │  ┌──────────────────┐  ┌──────────────────────────────────────┐ │   │
│  │  │  SomnolentConfig │  │       DeviceUtils                    │ │   │
│  │  │  (configuration) │  │  (auto-detect GPU)                   │ │   │
│  │  └──────────────────┘  └──────────────────────────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Module Structure

### 1. Core Module (`core/`)

**Purpose:** Main components of the SomnolentLLM system.

| File | Class | Description |
|------|-------|-------------|
| [`somnolent_llm.py`](../core/somnolent_llm.py) | `SomnolentLLM` | Main model class, loading, generation |
| [`sleep_engine.py`](../core/sleep_engine.py) | `SleepEngine` | Sleep cycles (NREM/REM/Deep Sleep) |
| [`fatigue_monitor.py`](../core/fatigue_monitor.py) | `FatigueMonitor` | Fatigue monitoring and sleep pressure |
| [`manifold_accumulator.py`](../core/manifold_accumulator.py) | `ManifoldAwareAccumulator` | Geometric gradient accumulation |
| [`csqn_optimizer.py`](../core/csqn_optimizer.py) | `CSQNOptimizer` | L-BFGS optimizer for sleep phase |

#### SomnolentLLM

**File:** [`core/somnolent_llm.py`](../core/somnolent_llm.py)

Main class combining all components:

```python
class SomnolentLLM:
    def __init__(self, config: SomnolentConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.adapter = None
        self.sleep_engine = None
        self.fatigue_monitor = None
        self.episodic_buffer = None

    def load_model(self) -> None: ...
    def load_tokenizer(self) -> None: ...
    def init_adapter(self) -> Qwen35Adapter: ...
    def init_buffers(self) -> EpisodicBuffer: ...
    def generate(self, prompt: str, **kwargs) -> GenerationOutput: ...
    def run_sleep_cycle(self) -> Dict[str, Any]: ...
```

#### SleepEngine

**File:** [`core/sleep_engine.py`](../core/sleep_engine.py)

Implements sleep phases:

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│    NREM     │────▶│     REM     │────▶│  Deep Sleep │
│ (Mamba      │     │  (replay)   │     │ (optimiza-  │
│  consol.)   │     │             │     │  tion)      │
└─────────────┘     └─────────────┘     └─────────────┘
     100 steps           50 steps          25 steps
```

**Methods:**
- `start_sleep()` — start sleep cycle
- `step()` — one step of current phase
- `wake_up()` — awakening
- `run_full_sleep_cycle()` — full cycle

#### FatigueMonitor

**File:** [`core/fatigue_monitor.py`](../core/fatigue_monitor.py)

Homeostatic monitoring:

```python
class FatigueMonitor:
    # Sleep pressure components:
    # - Adenosine level (accumulated "fatigue")
    # - Cortical entropy (prediction entropy)
    # - Metabolic debt (metabolic debt)
    # - Manifold curvature (trajectory curvature)

    def update(loss, grad_norm, logits, params, gradients) -> None: ...
    def get_pressure() -> SleepPressure: ...
    def get_natural_gradient() -> Dict[str, torch.Tensor]: ...
    def should_sleep(threshold) -> bool: ...
```

#### ManifoldAwareAccumulator

**File:** [`core/manifold_accumulator.py`](../core/manifold_accumulator.py)

Geometrically correct gradient accumulation:

```
Algorithm:
1. Initialize base point θ_0 on the manifold
2. For each step:
   - Parallel Transport gradient from T_{θ_t} to T_{θ_0}
   - Accumulate in tangent space
   - Update Fisher Information Matrix
3. Compute Natural Gradient: G^{-1} @ mean(transported_grads)
```

**Key methods:**
- `initialize_base_point(theta_0)` — base point
- `accumulate(theta_current, grad_current, fisher_diag)` — accumulation
- `_parallel_transport(theta_t, grad_t)` — parallel transport
- `compute_natural_gradient()` — natural gradient

#### CSQNOptimizer

**File:** [`core/csqn_optimizer.py`](../core/csqn_optimizer.py)

Conjugate Sleep Quasi-Newton optimizer:

```python
class CSQNOptimizer:
    # Components:
    # - L-BFGS direction (two-loop recursion)
    # - Fisher Information masking
    # - EWC regularization
    # - Natural Gradient warm start

    def step(closure) -> float: ...
    def step_with_natural_gradient(natural_gradient) -> None: ...
    def _lbfgs_direction(grad) -> torch.Tensor: ...
    def compute_ewc_penalty() -> torch.Tensor: ...
```

---

### 2. Adapters Module (`adapters/`)

**Purpose:** Model adaptation via LoRA.

| File | Class | Description |
|------|-------|-------------|
| [`base_adapter.py`](../adapters/base_adapter.py) | `BaseAdapter`, `LoRALinear` | Base class and LoRA layer |
| [`qwen35_adapter.py`](../adapters/qwen35_adapter.py) | `Qwen35Adapter` | Adapter for hybrid architecture |

#### LoRALinear

**File:** [`adapters/base_adapter.py`](../adapters/base_adapter.py)

LoRA-adapted linear layer:

```python
class LoRALinear(nn.Module):
    """
    W' = W + α * (B × A) / r

    where A and B are trainable low-rank matrices.
    """
    def __init__(self, in_features, out_features, r=16, ...):
        self.weight = original_linear.weight  # frozen
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.scaling = lora_alpha / r

    def forward(self, x) -> torch.Tensor:
        result = linear(x, self.weight, self.bias)
        lora_output = dropout(x) @ lora_A.T @ lora_B.T
        return result + lora_output * self.scaling
```

**Initialization methods:** See [`docs/LORA_INITIALIZATION.md`](./LORA_INITIALIZATION.md)

#### Qwen35Adapter

**File:** [`adapters/qwen35_adapter.py`](../adapters/qwen35_adapter.py)

Adapter for Qwen3.5 hybrid architecture:

```
# Pattern: "L-L-L-F-L-L-L-F-L-L-L-F-L-L-L-F..."
# Where:
# - L = linear_attention layer (frozen)
# - F = full_attention layer (trainable with LoRA)

class Qwen35Adapter(BaseAdapter):
    def _parse_hybrid_pattern(self) -> None:
        # Parse pattern and determine layer types
        ...

    def apply_adapter(module, module_name) -> nn.Module:
        # Apply LoRA to full_attention layers
        # Freeze linear_attention layers
        ...
```

---

### 3. Memory Module (`memory/`)

**Purpose:** Memory systems for storage and consolidation.

| File | Class | Description |
|------|-------|-------------|
| [`episodic_buffer.py`](../memory/episodic_buffer.py) | `EpisodicBuffer` | Episodic memory (Transformer) |
| [`qwen_state_buffer.py`](../memory/qwen_state_buffer.py) | `QwenStateBuffer` | linear_attention states (not used) |
| [`dmn_generator.py`](../memory/dmn_generator.py) | `DMNDreamGenerator` | "Dream" generation (REM phase) |

#### EpisodicBuffer

**File:** [`memory/episodic_buffer.py`](../memory/episodic_buffer.py)

Storage of Transformer layer activations:

```python
class EpisodicBuffer:
    # Components:
    # - LRU eviction when full
    # - Prioritization for replay
    # - Compression (PCA/quantization)

    def store(inputs, outputs, layer_idx, priority) -> None: ...
    def sample(batch_size, priority_sampling) -> List[EpisodicMemory]: ...
    def compress(method="pca") -> int: ...
```

#### DMNDreamGenerator

**File:** [`memory/dmn_generator.py`](../memory/dmn_generator.py)

"Dream" generation for REM phase:

```python
class DMNDreamGenerator(nn.Module):
    # Architecture:
    # - Transformer Encoder
    # - Embedding layer
    # - Output projection
    # - Temperature sampling

    def hallucinate(source_engram, variation_strength) -> EpisodicEngram: ...
    def verify_lucid(dream, critic_model) -> bool: ...
    def generate_variants(source_engram, num_variants) -> List[EpisodicEngram]: ...
```

---

### 4. Utils Module (`utils/`)

**Purpose:** Helper utilities.

| File | Class | Description |
|------|-------|-------------|
| [`config.py`](../utils/config.py) | `SomnolentConfig` | System configuration |
| [`device_utils.py`](../utils/device_utils.py) | - | Auto-detect devices |

---

## 🔄 Data Flows

### 1. Training (Awake Phase)

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Input      │────▶│  Model       │────▶│   Output     │
│   (tokens)   │     │  (forward)   │     │   (logits)   │
└──────────────┘     └──────┬───────┘     └──────────────┘
                            │
                     ┌──────▼───────┐
                     │   Loss       │
                     │  Computation │
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │   Backward   │
                     │   (grads)    │
                     └──────┬───────┘
                            │
              ┌─────────────┴─────────────┐
              │                           │
     ┌────────▼────────┐         ┌────────▼────────┐
     │ FatigueMonitor  │         │ EpisodicBuffer  │
     │ (gradient       │         │ (activation     │
     │  accumulation)  │         │  storage)       │
     └─────────────────┘         └─────────────────┘
```

### 2. Sleep (Sleep Phase)

```
┌─────────────────────────────────────────────────────────────────┐
│                        Sleep Cycle                              │
├─────────────────┬─────────────────┬─────────────────────────────┤
│     NREM        │      REM        │       Deep Sleep            │
├─────────────────┼─────────────────┼─────────────────────────────┤
│ • Consolidate   │ • Replay        │ • Optimize                  │
│   linear attn   │   episodic      │   memory                    │
│ • Transfer to   │   memories      │ • Prune                     │
│   long-term     │ • Generate      │   unimportant               │
│ • EMA update    │   dreams (DMN)  │   connections               │
└─────────────────┴─────────────────┴─────────────────────────────┘
         │                  │                    │
         ▼                  ▼                    ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ QwenStateBuffer │ │ EpisodicBuffer  │ │ Both Buffers    │
│ (not used)      │ │ + DMN Generator │ │ (compression)   │
└─────────────────┘ └─────────────────┘ └─────────────────┘
```

### 3. Manifold-Aware Gradient Flow

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│   Gradient   │────▶│ Parallel         │────▶│  Tangent     │
│   ∇L(θ_t)    │     │ Transport        │     │  Space T_θ0  │
└──────────────┘     │ g' = g - Γ·Δ·(Δ·g) │    └──────────────┘
                     └──────────────────┘
                            │
                     ┌──────▼───────┐
                     │  Accumulate  │
                     │  (history)   │
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │   Fisher     │
                     │   Weighting  │
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │   Natural    │
                     │   Gradient   │
                     │   G^{-1}∇L   │
                     └──────────────┘
```

---

## 🧬 Integration with Embryogenesis

### Embryogenesis Phases

See [`docs/EMBRYOGENESIS.md`](./EMBRYOGENESIS.md)

```
┌─────────────────┬─────────────────┬─────────────────────────┐
│  Phase 1:       │  Phase 2:       │  Phase 3:               │
│  GENETIC        │  SYNTHESIS      │  AWAKENING              │
│  (Inheritance)  │  (Synthesis)    │  (Awakening)            │
├─────────────────┼─────────────────┼─────────────────────────┤
│ • Parent models │ • Synthetic     │ • First sleep cycle     │
│ • LoRA init     │   memories      │ • Consolidation         │
│   (SVD/parent)  │ • Innate        │ • Manifold init         │
│                 │   patterns      │ • Ready for training    │
└─────────────────┴─────────────────┴─────────────────────────┘
```

### Embryogenesis Components

| Component | File | Description |
|-----------|------|-------------|
| Parent Model Repository | (planned) | Repository of parent models |
| Embryonic Synthesis | `memory/dmn_generator.py` | Generation of innate patterns |
| Embryonic Sleep | `core/sleep_engine.py` | First sleep cycle |

---

## 📊 System Configuration

### YAML Configuration

```yaml
# config.yaml
model_path: "/path/to/Qwen/Qwen3.5-2B"

# Hybrid architecture
hybrid_override_pattern: "L-L-L-F-L-L-L-F-L-L-L-F-L-L-L-F..."

# LoRA
lora_config:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.1
  init_method: "svd"  # zero, svd, parent, orthogonal

# Sleep
sleep_config:
  enabled: true
  nrem_duration: 100
  rem_duration: 50
  deep_sleep_duration: 25
  replay_ratio: 0.1

# Fatigue
fatigue_config:
  enabled: true
  fatigue_threshold: 0.7
  manifold_max_history: 1000

# Memory
memory_config:
  episodic_capacity: 1000
  compression_ratio: 0.5
  dream_ratio: 0.3

# Embryogenesis
embryogenesis:
  enabled: false
  parent_models: []
  num_synthetic_memories: 1000
```

---

## 🔗 Code References

### Core
- [`core/somnolent_llm.py`](../core/somnolent_llm.py) — main class
- [`core/sleep_engine.py`](../core/sleep_engine.py) — sleep cycles
- [`core/fatigue_monitor.py`](../core/fatigue_monitor.py) — fatigue monitoring
- [`core/manifold_accumulator.py`](../core/manifold_accumulator.py) — manifold accumulation
- [`core/csqn_optimizer.py`](../core/csqn_optimizer.py) — CSQN optimizer

### Adapters
- [`adapters/base_adapter.py`](../adapters/base_adapter.py) — base adapter
- [`adapters/qwen35_adapter.py`](../adapters/qwen35_adapter.py) — Qwen3.5 adapter

### Memory
- [`memory/episodic_buffer.py`](../memory/episodic_buffer.py) — episodic memory
- [`memory/qwen_state_buffer.py`](../memory/qwen_state_buffer.py) — linear_attention states (not used)
- [`memory/dmn_generator.py`](../memory/dmn_generator.py) — dream generator

### Utils
- [`utils/config.py`](../utils/config.py) — configuration
- [`utils/device_utils.py`](../utils/device_utils.py) — devices

---

## 📚 Related Documentation

- [`README.md`](../README.md) — general project overview
- [`LORA_INITIALIZATION.md`](./LORA_INITIALIZATION.md) — LoRA initialization
- [`MATHEMATICAL_DETAILS.md`](./MATHEMATICAL_DETAILS.md) — mathematical foundations
- [`EMBRYOGENESIS.md`](./EMBRYOGENESIS.md) — embryogenesis
