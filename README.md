# T2I-L2P Pinokio Launcher

This launcher installs and runs Tencent Youtu Research's T2I-L2P Gradio demo for evaluating L2P pixel-space text-to-image generation.

## What It Does

- Clones `TencentYoutuResearch/T2I-L2P` into `app/`.
- Installs PyTorch, T2I-L2P, Gradio, and runtime dependencies in `app/env`.
- Runs a Pinokio wrapper around the upstream Gradio demo.
- Downloads the default L2P and Z-Image-Turbo assets from Hugging Face when needed.

The default model download is large: L2P is about 19.6 GB, and the Z-Image-Turbo text encoder/tokenizer assets add more data. A CUDA GPU is required for practical use.

## How To Use

In Pinokio, download this installer repo:

```text
https://github.com/tehmod/t2i-l2p-pinokio
```

Then:

1. Click **Install**.
2. Optionally click **Download Models** to prefetch model weights.
3. Click **Start**.
4. Open the Web UI and generate images from prompts.

## Platform Notes

Linux with an NVIDIA CUDA GPU is the primary target. Windows with an NVIDIA GPU is also wired through the launcher torch installer, but it has not been fully validated yet. CPU-only systems are not expected to run T2I-L2P successfully because the wrapper requires CUDA.

## Runtime Configuration

Set these environment variables in Pinokio before starting if you need custom paths or behavior:

| Variable | Default | Description |
| --- | --- | --- |
| `L2P_MAIN_MODEL_PATH` | unset | Local `model-1k-merge.safetensors` path. Overrides Hugging Face download. |
| `L2P_TEXT_ENCODER_PATHS` | unset | Comma-separated local text encoder shard paths. |
| `L2P_TOKENIZER_PATH` | unset | Local tokenizer directory path. |
| `L2P_MODEL_ID` | `zhen-nan/L2P` | Hugging Face repo for the L2P merged model. |
| `L2P_MODEL_PATTERN` | `model-1k-merge.safetensors` | File pattern for the L2P model. |
| `L2P_TEXT_ENCODER_ID` | `Tongyi-MAI/Z-Image-Turbo` | Hugging Face repo for the text encoder. |
| `L2P_TEXT_ENCODER_PATTERN` | `text_encoder/*.safetensors` | File pattern for text encoder shards. |
| `L2P_TOKENIZER_ID` | `Tongyi-MAI/Z-Image-Turbo` | Hugging Face repo for tokenizer files. |
| `L2P_TOKENIZER_PATTERN` | `tokenizer/` | Tokenizer directory pattern. |
| `L2P_MAX_GPUS` | `8` | Maximum CUDA devices to load pipelines on. |
| `L2P_SERVER_PORT` | `23231` | Gradio server port. |
| `L2P_OFFLOAD_TEXT_ENCODER` | `true` | Move the text encoder to CPU between requests to reduce VRAM pressure. |
| `L2P_SHARE` | `false` | Enable Gradio public sharing. |

## HTTP API

The Gradio app exposes a named `generate` endpoint while the server is running.

### JavaScript

```javascript
import { Client } from "@gradio/client";

const client = await Client.connect("http://127.0.0.1:23231");
const result = await client.predict("/generate", {
  prompt: "an origami pig on fire in the middle of a dark room",
  negative_prompt: "",
  num_inference_steps: 30,
  cfg_scale: 2.0,
  height: 1024,
  width: 1024,
  seed: 42
});

console.log(result.data);
```

### Python

```python
from gradio_client import Client

client = Client("http://127.0.0.1:23231")
result = client.predict(
    prompt="an origami pig on fire in the middle of a dark room",
    negative_prompt="",
    num_inference_steps=30,
    cfg_scale=2.0,
    height=1024,
    width=1024,
    seed=42,
    api_name="/generate",
)
print(result)
```

### Curl

```bash
curl -s http://127.0.0.1:23231/gradio_api/call/generate \
  -H "Content-Type: application/json" \
  -d '{
    "data": [
      "an origami pig on fire in the middle of a dark room",
      "",
      30,
      2.0,
      1024,
      1024,
      42
    ]
  }'
```

The curl response contains an event id. Fetch the streamed result with:

```bash
curl -N http://127.0.0.1:23231/gradio_api/call/generate/<event_id>
```
