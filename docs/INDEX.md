# SomnolentLLM Documentation Index

**Version:** 1.0
**Date:** 2026-04-09
**Status:** Complete

---

## 📚 Document List

### Core Documents

| Document | Description | Status |
|----------|-------------|--------|
| [`README.md`](../README.md) | General project overview, quick start | ✓ Ready |
| [`CONCEPT.md`](./CONCEPT.md) | 🆕 **Project Idea** — philosophy and concepts | ✓ Ready |
| [`ARCHITECTURE.md`](./ARCHITECTURE.md) | Complete system architecture | ✓ Ready |
| [`LORA_INITIALIZATION.md`](./LORA_INITIALIZATION.md) | LoRA initialization guide | ✓ Ready |
| [`MATHEMATICAL_DETAILS.md`](./MATHEMATICAL_DETAILS.md) | Mathematical foundations of algorithms | ✓ Ready |
| [`EMBRYOGENESIS.md`](./EMBRYOGENESIS.md) | **Model birth concept** | ✓ Ready |
| [`QWEN35_PARENT_PAIR.md`](./QWEN35_PARENT_PAIR.md) | **Working pair for embryogenesis** | ✓ Ready |

### Additional Documents

| Document | Description |
|----------|-------------|
| [`EMBRYONIC_MODE.md`](./EMBRYONIC_MODE.md) | Live embryo via HTTP API |
| [`EMBRYO_QUICKSTART.md`](./EMBRYO_QUICKSTART.md) | Quick start with embryo |
| [`SERVER.md`](./SERVER.md) | Server documentation |

### Configuration

| File | Description |
|------|-------------|
| [`config.example.yaml`](../config.example.yaml) | Example configuration |
| [`requirements.txt`](../requirements.txt) | Python dependencies |
| [`setup.py`](../setup.py) | Package installation |

---

## 🗺️ Topic Navigation

### For New Users

1. **Getting Started:**
   - [`README.md`](../README.md) — installation and quick start
   - [`config.example.yaml`](../config.example.yaml) — configuration

2. **Understanding the Architecture:**
   - [`ARCHITECTURE.md`](./ARCHITECTURE.md) — components and data flow

3. **First Training Run:**
   - Examples in [`examples/`](../examples/)

### For Developers

1. **Deep Understanding:**
   - [`MATHEMATICAL_DETAILS.md`](./MATHEMATICAL_DETAILS.md) — mathematics of algorithms
   - [`LORA_INITIALIZATION.md`](./LORA_INITIALIZATION.md) — LoRA details

2. **Extending Functionality:**
   - [`ARCHITECTURE.md`](./ARCHITECTURE.md) — module structure
   - [`EMBRYOGENESIS.md`](./EMBRYOGENESIS.md) — extension concepts

3. **Debugging and Optimization:**
   - See source code and examples

### For Researchers

1. **Mathematical Foundations:**
   - [`MATHEMATICAL_DETAILS.md`](./MATHEMATICAL_DETAILS.md) — Riemannian geometry, Natural Gradient

2. **Novel Methods:**
   - [`EMBRYOGENESIS.md`](./EMBRYOGENESIS.md) — biologically inspired learning
   - [`LORA_INITIALIZATION.md`](./LORA_INITIALIZATION.md) — SVD/parent initialization

---

## 📂 Project Structure

```
somnolent_llm/
├── docs/                      # Documentation
│   ├── INDEX.md               # This file
│   ├── ARCHITECTURE.md        # System architecture
│   ├── LORA_INITIALIZATION.md # LoRA initialization
│   ├── MATHEMATICAL_DETAILS.md# Mathematical foundations
│   └── EMBRYOGENESIS.md       # Embryogenesis
│
├── core/                      # Core modules
│   ├── somnolent_llm.py       # Main class
│   ├── sleep_engine.py        # Sleep cycles
│   ├── fatigue_monitor.py     # Fatigue monitoring
│   ├── manifold_accumulator.py# Manifold-aware accumulation
│   └── csqn_optimizer.py      # CSQN optimizer
│
├── adapters/                  # Adapters
│   ├── base_adapter.py        # Base class
│   ├── qwen35_adapter.py      # Qwen3.5 adapter
│   └── LoRA initialization → docs/LORA_INITIALIZATION.md
│
├── memory/                    # Memory systems
│   ├── episodic_buffer.py     # Episodic memory
│   ├── qwen_state_buffer.py   # linear_attention states (not used)
│   └── dmn_generator.py       # Dream generator
│
├── utils/                     # Utilities
│   ├── config.py              # Configuration
│   └── device_utils.py        # Device utilities
│
└── examples/                  # Examples
    ├── train_local.py         # Training
    ├── birth_example.py       # Embryogenesis
    └── embryogenesis.py       # Full pipeline
```

---

## 🔗 Quick Links

### By Module

| Module | Code Files | Documentation |
|--------|-----------|--------------|
| **Core** | [`core/*.py`](../core/) | [`ARCHITECTURE.md`](./ARCHITECTURE.md), [`MATHEMATICAL_DETAILS.md`](./MATHEMATICAL_DETAILS.md) |
| **Adapters** | [`adapters/*.py`](../adapters/) | [`LORA_INITIALIZATION.md`](./LORA_INITIALIZATION.md) |
| **Memory** | [`memory/*.py`](../memory/) | [`EMBRYOGENESIS.md`](./EMBRYOGENESIS.md) |
| **Utils** | [`utils/*.py`](../utils/) | [`README.md`](../README.md) |

### By Feature

| Feature | Documentation | Code |
|---------|--------------|-----|
| LoRA initialization | [`LORA_INITIALIZATION.md`](./LORA_INITIALIZATION.md) | [`adapters/base_adapter.py`](../adapters/base_adapter.py), [`adapters/qwen35_adapter.py`](../adapters/qwen35_adapter.py) |
| Sleep cycles | [`ARCHITECTURE.md`](./ARCHITECTURE.md) | [`core/sleep_engine.py`](../core/sleep_engine.py) |
| Manifold accumulation | [`MATHEMATICAL_DETAILS.md`](./MATHEMATICAL_DETAILS.md) | [`core/manifold_accumulator.py`](../core/manifold_accumulator.py) |
| CSQN optimizer | [`MATHEMATICAL_DETAILS.md`](./MATHEMATICAL_DETAILS.md) | [`core/csqn_optimizer.py`](../core/csqn_optimizer.py) |
| Embryogenesis | [`EMBRYOGENESIS.md`](./EMBRYOGENESIS.md) | [`memory/dmn_generator.py`](../memory/dmn_generator.py) |

---

## 🎯 Reading Recommendations

### By Task

| Task | Recommended Documents |
|------|----------------------|
| **Installation and running** | [`README.md`](../README.md) → [`config.example.yaml`](../config.example.yaml) |
| **Understanding the system** | [`ARCHITECTURE.md`](./ARCHITECTURE.md) |
| **Fine-tuning** | [`LORA_INITIALIZATION.md`](./LORA_INITIALIZATION.md) → [`MATHEMATICAL_DETAILS.md`](./MATHEMATICAL_DETAILS.md) |
| **Research** | [`MATHEMATICAL_DETAILS.md`](./MATHEMATICAL_DETAILS.md) → [`EMBRYOGENESIS.md`](./EMBRYOGENESIS.md) |

### Study Order

**For beginners:**
```
1. README.md (general overview)
2. ARCHITECTURE.md (components)
3. examples/ (practice)
4. LORA_INITIALIZATION.md (adapter details)
```

**For developers:**
```
1. ARCHITECTURE.md (structure)
2. MATHEMATICAL_DETAILS.md (algorithms)
3. core/*.py (code)
```

**For researchers:**
```
1. MATHEMATICAL_DETAILS.md (mathematics)
2. EMBRYOGENESIS.md (concepts)
3. LORA_INITIALIZATION.md (methods)
```

---

## 📖 External Resources

### Academic Papers

1. **LoRA:** Hu et al. (2021) — https://arxiv.org/abs/2106.09685
2. **Natural Gradient:** Amari (1998) — Neural Computation
3. **L-BFGS:** Nocedal (1980) — Mathematics of Computation
4. **EWC:** Kirkpatrick et al. (2017) — https://arxiv.org/abs/1612.00796

### Dependency Documentation

- **PyTorch:** https://pytorch.org/docs/
- **Transformers:** https://huggingface.co/docs/transformers
- **Qwen3.5:** https://huggingface.co/Qwen

---

## 📝 Glossary

| Term | Definition |
|------|------------|
| **LoRA** | Low-Rank Adaptation — fine-tuning method via low-rank matrices |
| **Manifold** | Parameter space of the model |
| **Natural Gradient** | Gradient that accounts for the geometry of the manifold |
| **Parallel Transport** | Moving a vector along a curve on the manifold |
| **Fisher Information** | Measure of information about parameters in data |
| **L-BFGS** | Limited-memory BFGS — quasi-Newton optimization method |
| **EWC** | Elastic Weight Consolidation — regularization for continual learning |
| **NREM/REM** | Sleep phases (Non-REM / Rapid Eye Movement) |
| **DMN** | Default Mode Network — "dream" generator |
| **Embryogenesis** | Concept of model "birth" with heredity |

---

## 📞 Support

- **Issues:** GitHub Issues
- **Discussion:** GitHub Discussions
- **Email:** (not configured)

---

**Last updated:** 2026-04-09
