# 🤰 Live Embryo (Embryonic Mode)

**Online embryo feeding via HTTP/WebSocket instead of a static dataset.**

The embryo as an **online agent** that consumes a stream of consciousness from the environment until "birth".

---

## 🌐 Architecture

**Important:** The embryonic and inference servers **do not run simultaneously**. These are different phases:

```
┌─────────────────────┐     ┌──────────────┐     ┌─────────────────────┐
│  EmbryonicServer    │────▶│   Birth      │────▶│  InferenceServer    │
│  (prenatal phase)   │     │   (birth)    │     │  (postnatal phase)  │
│  port 8080          │     │              │     │  port 8000          │
└─────────────────────┘     └──────────────┘     └─────────────────────┘
       ↓                          ↓                        ↓
   Feeding                  Adapter                  Generation
   WebSocket/HTTP           creation                 text, sleep
```

---

## 🚀 Quick Start

### 1. Prenatal Phase (Feeding the Embryo)

```bash
# Launch EmbryonicServer
python3 server.py --mode embryonic --port 8080

# Or directly
python3 -m servers.embryonic_server --config server_config.yaml --port 8080
```

### 2. Feeding

```bash
# Status
curl http://localhost:8080/embryo/status

# Feed
curl -X POST http://localhost:8080/embryo/feed \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world", "source": "ambient"}'

# Stream feeding
python3 client/feed_embryo.py --url http://localhost:8080 \
  --stream news --count 50
```

### 3. Birth

When `ready_for_birth: true`:
```bash
# Via API
curl -X POST http://localhost:8080/embryo/birth

# Or via script
python3 -m scripts.birth --config server_config.yaml
```

### 4. Postnatal Phase (Inference)

```bash
# Launch InferenceServer with the born adapter
python3 server.py --mode inference --port 8000

# Or directly
python3 -m servers.inference_server --config server_config.yaml --port 8000
```

---

## 📊 API Endpoints

### Embryonic Server (port 8080)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/embryo/status` | GET | Saturation status (saturation 0-1) |
| `/embryo/feed` | POST | Feed the embryo with data |
| `/embryo/birth` | POST | Artificial birth |
| `/embryo/stream` | WS | WebSocket for live stream |

### Inference Server (port 8000)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/generate` | POST | Text generation |
| `/sleep` | POST | Forced consolidation |
| `/save` | POST | Save checkpoint |
| `/load` | POST | Load checkpoint |
| `/status` | GET | Model status |

---

## 🧠 Saturation Criteria (When to Birth?)

The embryo reaches maturity when **one** of the conditions is met:

| Criterion | Description | Default Value |
|-----------|-------------|---------------|
| **Min. time** | Cannot birth too early | 1 hour |
| **Max. time** | Forced birth | 12 hours |
| **Entropy** | Entropy stopped decreasing | Δ < 0.1 |
| **Buffer** | Memory overflow | 10000 memories |

### Saturation Math

**Saturation level** (0.0 - 1.0):
```
saturation = 0.3 * time_ratio + 0.3 * surprise_ratio + 0.4 * buffer_ratio
```

**Surprise** (entropy of hidden states):
```python
surprise = std(hidden_states) / 5.0  # Normalized to 0-1
```

---

## 🎯 Emotional Coloring

Emotions affect the learning rate (like cortisol/dopamine):

| Emotion | LR Multiplier | Description |
|---------|---------------|-------------|
| `stress` | 1.5x | Stress accelerates learning |
| `joy` | 1.2x | Joy moderately accelerates |
| `fear` | 1.3x | Fear accelerates |
| `calm` | 0.8x | Relaxation — slower |
| `neutral` | 1.0x | Neutral |

**Example:**
```bash
curl -X POST http://localhost:8080/embryo/feed \
  -d '{"text": "...", "emotional_tone": "stress"}'
```

---

## 🔧 Configuration

### server_config.yaml

```yaml
# === SERVER SETTINGS ===
host: "0.0.0.0"
port: 8000  # Inference server port

# === EMBRYONIC MODE ===
embryonic_mode:
  enabled: true
  port: 8080
  auto_birth: true
  min_gestation_hours: 1.0
  max_gestation_hours: 12.0
  max_memories: 10000
  entropy_threshold: 0.1

# === FATIGUE ===
fatigue:
  enabled: true
  check_interval_sec: 60
  fatigue_threshold: 0.7
  auto_sleep: true

# === SLEEP ===
sleep:
  enabled: true
  sleep_cycles: 2
  nrem_steps: 30
  rem_steps: 10
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `false` | Enable the mode |
| `port` | `8080` | Embryonic server port |
| `auto_birth` | `true` | Auto-birth on saturation |
| `min_gestation_hours` | `1.0` | Min. gestation time |
| `max_gestation_hours` | `12.0` | Max. gestation time |
| `max_memories` | `10000` | Buffer capacity |
| `entropy_threshold` | `0.1` | Saturation threshold by entropy |

---

## 📈 Monitoring

### Logging

The server outputs logs to the console:

```
🤰 EMBRYONIC MODE ENABLED (port 8080)
✅ EmbryonicServer initialized
  🧠 Surprise: 0.4521 | Source: news | Tone: neutral
  🧠 Surprise: 0.3102 | Source: math | Tone: joy
  📊 Entropy stabilized: 0.2341 (change: 0.0823)
  🎉 Embryo reached maturity! Ready for birth.
```

---

## 🧪 Full Cycle Testing

### Terminal 1: Launch Server

```bash
# Prenatal phase
python3 server.py --mode embryonic --port 8080
```

### Terminal 2: Feeding and Wait for Birth

```bash
# Feeding + monitoring
python3 client/feed_embryo.py --url http://localhost:8080 \
  --stream news --count 100 --delay 0.05 --wait-birth
```

### Terminal 3: After Birth → Launch Inference

```bash
# Postnatal phase
python3 server.py --mode inference --port 8000

# Test generation
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "max_new_tokens": 128}'
```

---

## 🐛 Troubleshooting

### Error: "Connection refused" on port 8080

**Cause:** EmbryonicServer is not running.

**Solution:**
```bash
python3 server.py --mode embryonic --port 8080
```

### Error: "Embryo not saturated yet"

**Cause:** Attempted birth before saturation.

**Solution:** Continue feeding:
```bash
python3 client/feed_embryo.py --url http://localhost:8080 \
  --stream code --count 200
```

### Backpressure (buffer_full)

**Cause:** Queue overflow (1000 elements).

**Solution:** Increase `max_queue_size` or reduce feeding speed.

---

## 📚 See also

- [EMBRYO_QUICKSTART.md](EMBRYO_QUICKSTART.md) — Quick start
- [README.md](../README.md) — General information
- [servers/__init__.py](../servers/__init__.py) — Server module
