# SomnolentLLM: An LLM with Sleep and Fatigue

> **Concept:** Large language models that sleep, get tired, and are born — like living organisms.

---

## The Core Idea

Traditional LLMs are static: trained → frozen → deployed. SomnolentLLM works differently — it's a **living system** with biologically inspired mechanisms:

### 💤 Sleep

The model periodically "falls asleep" — going through NREM/REM/Deep Sleep cycles for knowledge consolidation. During sleep:

- **NREM** — consolidates recent experience, transfers to long-term memory
- **REM** — "dreams" — generates synthetic memories, reinforces patterns
- **Deep Sleep** — optimizes and compresses memory, discards noise

**Why:** Like humans, sleep improves knowledge quality, prevents catastrophic interference during continued learning.

### 😴 Fatigue

The model tracks its own "fatigue" through a homeostatic monitor. When fatigue grows — the model "wants to sleep". Fatigue metrics:

- **Adenosine** — accumulated learning gradients
- **Cortical entropy** — prediction chaos
- **Manifold curvature** — optimization trajectory curvature

**Why:** Automatic decision on when to sleep — not by schedule, but by state.

### 🧬 Embryogenesis

A model can be "born" — initialized from the knowledge of parent models through SVD decomposition of LoRA adapters. The process:

1. **Genetic phase** — inheriting knowledge from parent models (distillation)
2. **Synthesis phase** — generating synthetic memories
3. **Awakening** — first sleep cycle, waking up

**Why:** Fast initialization of a new model without training from scratch, preserving parent knowledge.

### 🌐 Live Embryo

An embryo can be fed online via HTTP API — data arrives in real-time, the model "grows" until saturation, then is born.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   SomnolentLLM                          │
│                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐ │
│  │ Sleep Engine │  │   Fatigue    │  │   Manifold    │ │
│  │ NREM/REM/DS  │  │   Monitor    │  │ Accumulator   │ │
│  └──────────────┘  └──────────────┘  └───────────────┘ │
│                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐ │
│  │  Episodic    │  │    DMN       │  │  LoRA Adapter │ │
│  │  Buffer      │  │  Generator   │  │  (trainable)   │ │
│  └──────────────┘  └──────────────┘  └───────────────┘ │
└─────────────────────────────────────────────────────────┘
```

### Key Components

| Component | Role |
|-----------|------|
| **SleepEngine** | FSM of sleep cycles (NREM → REM → Deep Sleep) |
| **FatigueMonitor** | Homeostatic sleep pressure |
| **ManifoldAccumulator** | Geometrically correct gradients |
| **EpisodicBuffer** | Activation storage with LRU eviction |
| **DMNGenerator** | "Dream" generation in REM phase |
| **LoRA Adapter** | Low-rank adaptation (target layers only) |

---

## Why Is This Needed?

### Problems with Modern LLMs

1. **Catastrophic interference** — fine-tuning forgets the old
2. **Static models** — don't adapt to new data after training
3. **No self-regulation** — impossible to tell when the model is "tired"
4. **Expensive training** — every time from scratch or large fine-tuning

### Our Approach

| Problem | SomnolentLLM Solution |
|---------|----------------------|
| Interference | Sleep consolidates knowledge |
| Static | Continual learning + sleep |
| No self-regulation | Fatigue monitor → auto-sleep |
| Expensive training | LoRA + embryogenesis |

---

## Base Model: Qwen3.5

We use Qwen3.5-2B as the embryo with a hybrid architecture:

- **linear_attention** layers (18 total) — frozen, fast
- **full_attention** layers (6 total) — trained via LoRA

This gives a balance between speed and quality during training.

---

## Use Cases

### 1. Continual Learning on a Data Stream

```
Data → Model → Fatigue → Sleep → Improved Model
```

The model constantly learns, but periodically sleeps to consolidate.

### 2. Birth of a Specialized Model

```
Parent Model A + Parent Model B → Embryogenesis → Birth → Fine-tuning
```

Fast initialization from the knowledge of several models.

### 3. Online Embryo Feeding

```
HTTP API → Embryo → Saturation → Birth → Inference
```

The model grows on your data in real-time.

---

## Current Status

✅ **Embryogenesis completed** — the model was successfully born
- Perplexity: 9.62 (baseline: 9.69)
- OOM errors: 0
- Generation: coherent text

⏸️ **Project on pause** — code works, but development is suspended

---

## Project Structure

```
somnolent_llm/
├── core/           # Core: sleep, fatigue, birth
├── adapters/       # LoRA adapters for Qwen3.5
├── memory/         # Episodic memory and dream generators
├── utils/          # Configuration, utilities
├── examples/       # Usage examples
├── docs/           # Documentation
└── scripts/        # Embryo feeding scripts
```

---

## Documentation

| Document | Description |
|----------|-------------|
| [README](../README.md) | Quick start, API, commands |
| [ARCHITECTURE](./ARCHITECTURE.md) | Detailed architecture |
| [EMBRYOGENESIS](./EMBRYOGENESIS.md) | Model birth process |
| [LORA_INITIALIZATION](./LORA_INITIALIZATION.md) | LoRA initialization methods |
| [MATHEMATICAL_DETAILS](./MATHEMATICAL_DETAILS.md) | Mathematics of algorithms |

---

## Project Philosophy

SomnolentLLM is an experiment at the intersection of neuroscience and machine learning.

**Hypothesis:** Biologically inspired mechanisms (sleep, fatigue, embryogenesis) can improve continual LLM learning, making it more stable and efficient.

**Not aiming to:**
- Precisely model biological sleep
- Be a production-ready solution for all scenarios
- Replace traditional fine-tuning methods

**Exploring:**
- The impact of memory consolidation on LLM quality
- Self-regulation through homeostatic mechanisms
- Model initialization through "inheritance"

---

## Project History

This project was started on **March 15, 2026**. Over the following weeks it was actively developed — sleep mechanics, fatigue monitoring, embryogenesis, and an HTTP server for online embryo feeding were implemented. This codebase represents a snapshot of the system at the point when development was paused.

---

## License

MIT License

## Contact

GitHub Issues for questions and discussions
