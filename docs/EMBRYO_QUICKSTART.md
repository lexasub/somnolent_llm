# 🚀 Quick Start: Live Embryo

## 📋 Architecture

**Important:** The embryonic and inference servers **do not run simultaneously**. These are different phases of the model's life:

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

## 📖 Full Cycle

### Phase 1: Prenatal Development (Feeding the Embryo)

#### 1.1 Launch Embryonic Server

```bash
cd /home/su/src/local/somnolent_llm

# Launch EmbryonicServer (port 8080)
python3 -m servers.embryonic_server --config server_config.yaml --port 8080
```

Expected log output:
```
============================================================
EmbryonicServer initialized
  Host: 0.0.0.0
  Port: 8080
  Auto Birth: true
============================================================
🚀 Starting EmbryonicServer on 0.0.0.0:8080
```

#### 1.2 Check Status

```bash
# Via curl
curl http://localhost:8080/embryo/status | python3 -m json.tool

# Or via client
python3 client/feed_embryo.py --url http://localhost:8080 --status
```

#### 1.3 Feeding the Embryo

**Single data point:**
```bash
curl -X POST http://localhost:8080/embryo/feed \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Euler theorem: e^(iπ) + 1 = 0",
    "source": "math",
    "complexity": 0.9,
    "emotional_tone": "joy"
  }'
```

**Stream feeding (news):**
```bash
python3 client/feed_embryo.py --url http://localhost:8080 \
  --stream news --count 50 --delay 0.1
```

**Stream feeding (code):**
```bash
python3 client/feed_embryo.py --url http://localhost:8080 \
  --stream code --count 100 --delay 0.05
```

**WebSocket (live stream):**
```python
import asyncio
import websockets

async def feed_stream():
    async with websockets.connect("ws://localhost:8080/embryo/stream") as ws:
        for i in range(100):
            await ws.send(f"Data #{i}: stream of consciousness...")
            response = await ws.recv()
            print(f"Saturation: {response['saturation']:.2%}")

asyncio.run(feed_stream())
```

#### 1.4 Monitoring Saturation

```bash
# Continuous monitoring
watch -n 2 'curl -s http://localhost:8080/embryo/status | python3 -c "import sys,json; d=json.load(sys.stdin); print(f\"Saturation: {d[\"saturation_level\"]:.1%} | Ready: {d[\"ready_for_birth\"]}\")"'
```

---

### Phase 2: Birth

When the embryo is saturated (`ready_for_birth: true`), the final adapter is created:

```bash
# Birth script (creates ./output/born_adapter.pt)
python3 -m scripts.birth --config server_config.yaml

# Or manually via API
curl -X POST http://localhost:8080/embryo/birth
```

After birth:
- Adapter is saved to `./output/born_adapter.pt`
- Embryonic server stops
- **Postnatal phase begins**

---

### Phase 3: Postnatal Development (Inference)

#### 3.1 Launch Inference Server

```bash
# Launch InferenceServer with the born adapter (port 8000)
python3 -m servers.inference_server \
  --config server_config.yaml \
  --port 8000
```

#### 3.2 Text Generation

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain what LoRA is",
    "max_new_tokens": 256
  }'
```

#### 3.3 Sleep (Memory Consolidation)

```bash
curl -X POST http://localhost:8000/sleep \
  -d '{"cycles": 2}'
```

---

## 📊 API Reference

### Embryonic Server (port 8080)

#### GET /embryo/status

```json
{
  "phase": "prenatal",
  "saturation_level": 0.45,
  "gestation_hours": 2.5,
  "total_samples": 150,
  "ready_for_birth": false,
  "memories_stored": 120,
  "buffer_capacity": 10000
}
```

#### POST /embryo/feed

**Request:**
```json
{
  "text": "Training data",
  "source": "ambient",
  "complexity": 0.5,
  "emotional_tone": "neutral"
}
```

**Response:**
```json
{
  "accepted": true,
  "saturation": 0.45,
  "queue_size": 3
}
```

#### POST /embryo/birth

**Success:**
```json
{
  "status": "born",
  "model_path": "./output/born_model.pt"
}
```

**Error (early birth):**
```json
{
  "status": "error",
  "message": "Embryo not saturated yet (saturation: 45%)",
  "saturation": 0.45
}
```

#### WS /embryo/stream

```python
import asyncio
import websockets

async def feed():
    async with websockets.connect("ws://localhost:8080/embryo/stream") as ws:
        await ws.send("Data 1")
        print(await ws.recv())

asyncio.run(feed())
```

---

### Inference Server (port 8000)

#### POST /generate

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "max_new_tokens": 128}'
```

#### POST /sleep

```bash
curl -X POST http://localhost:8000/sleep -d '{"cycles": 2}'
```

#### GET /status

```bash
curl http://localhost:8000/status | python3 -m json.tool
```

---

## 🎯 Configuration

### server_config.yaml

```yaml
# === SERVER SETTINGS ===
host: "0.0.0.0"
port: 8000  # Inference server port

# === EMBRYONIC MODE ===
embryonic_mode:
  enabled: true              # Enable embryonic mode
  port: 8080                 # Embryonic server port
  auto_birth: true           # Auto-birth on saturation
  min_gestation_hours: 1.0   # Min. gestation time
  max_gestation_hours: 12.0  # Max. gestation time
  max_memories: 10000        # Buffer capacity
  entropy_threshold: 0.1     # Saturation threshold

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

---

## 🐛 Troubleshooting

### "Connection refused" on port 8080

**Cause:** EmbryonicServer is not running.

**Solution:**
```bash
python3 -m servers.embryonic_server --config server_config.yaml --port 8080
```

### "Connection refused" on port 8000

**Cause:** InferenceServer is not running.

**Solution:**
```bash
python3 -m servers.inference_server --config server_config.yaml --port 8000
```

### "Embryo not saturated yet"

**Cause:** Attempted birth before saturation.

**Solution:** Continue feeding until `ready_for_birth: true`:
```bash
python3 client/feed_embryo.py --url http://localhost:8080 \
  --stream news --count 100
```

### "Buffer full" (WebSocket)

**Cause:** Queue overflow (1000 elements).

**Solution:** Reduce feeding speed or increase `max_queue_size`.

---

## 📚 Documentation

- [docs/EMBRYONIC_MODE.md](EMBRYONIC_MODE.md) — Full documentation
- [README.md](../README.md) — General information
