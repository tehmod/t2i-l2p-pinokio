const PINOKIO_APP = String.raw`import argparse
import os
import threading

import gradio as gr
import torch

from diffsynth.pipelines.z_image_L2P import ModelConfig, ZImagePipeline


MODEL_BASE = os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", "./models")
DOWNLOAD_SOURCE = os.environ.get("DIFFSYNTH_DOWNLOAD_SOURCE", "huggingface")


def env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


def env_int(name, default):
    value = os.environ.get(name)
    if not value:
        return default
    return int(value)


def env_float(name, default=None):
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return float(value)


def split_paths(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def make_config(path_env, model_id_env, default_model_id, pattern_env, default_pattern, multi_path=False):
    path = os.environ.get(path_env)
    if path:
        return ModelConfig(path=split_paths(path) if multi_path else path)
    return ModelConfig(
        model_id=os.environ.get(model_id_env, default_model_id),
        origin_file_pattern=os.environ.get(pattern_env, default_pattern),
        download_source=DOWNLOAD_SOURCE,
        local_model_path=MODEL_BASE,
    )


def resolve_config(config):
    config.download_if_necessary()
    if isinstance(config.path, list):
        config.path = sorted(config.path)
    return config


def build_configs():
    main_model = make_config(
        "L2P_MAIN_MODEL_PATH",
        "L2P_MODEL_ID",
        "zhen-nan/L2P",
        "L2P_MODEL_PATTERN",
        "model-1k-merge.safetensors",
    )
    text_encoder = make_config(
        "L2P_TEXT_ENCODER_PATHS",
        "L2P_TEXT_ENCODER_ID",
        "Tongyi-MAI/Z-Image-Turbo",
        "L2P_TEXT_ENCODER_PATTERN",
        "text_encoder/*.safetensors",
        multi_path=True,
    )
    tokenizer = make_config(
        "L2P_TOKENIZER_PATH",
        "L2P_TOKENIZER_ID",
        "Tongyi-MAI/Z-Image-Turbo",
        "L2P_TOKENIZER_PATTERN",
        "tokenizer/",
    )
    return main_model, text_encoder, tokenizer


def download_models():
    configs = build_configs()
    for config in configs:
        resolved = resolve_config(config)
        print(f"Ready: {resolved.path}", flush=True)


def select_gpu_ids(max_gpus):
    if not torch.cuda.is_available():
        raise RuntimeError("T2I-L2P requires CUDA. No CUDA GPU is visible to PyTorch.")
    gpu_count = torch.cuda.device_count()
    gpu_ids = list(range(gpu_count))
    ranked = []
    for gpu_id in gpu_ids:
        try:
            free, total = torch.cuda.mem_get_info(gpu_id)
            ranked.append((gpu_id, free, total))
        except Exception:
            ranked.append((gpu_id, 0, 0))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return [gpu_id for gpu_id, _, _ in ranked[:max_gpus]]


def load_pipeline(device, main_model, text_encoder, tokenizer):
    pipe = ZImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[main_model, text_encoder],
        tokenizer_config=tokenizer,
        vram_limit=env_float("L2P_VRAM_LIMIT_GB"),
    )
    if env_bool("L2P_OFFLOAD_TEXT_ENCODER", True) and pipe.text_encoder is not None:
        pipe.offload_text_encoder = True
        pipe.text_encoder.to("cpu")
        torch.cuda.empty_cache()
    return pipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    if args.download_only:
        download_models()
        return

    main_model, text_encoder, tokenizer = [resolve_config(config) for config in build_configs()]
    max_gpus = env_int("L2P_MAX_GPUS", 8)
    gpu_ids = select_gpu_ids(max_gpus)
    print(f"Will load pipelines on CUDA devices: {gpu_ids}", flush=True)

    pipelines = {}
    gpu_locks = {}
    for gpu_id in gpu_ids:
        device = f"cuda:{gpu_id}"
        print(f"Loading pipeline on {device}...", flush=True)
        pipelines[gpu_id] = load_pipeline(device, main_model, text_encoder, tokenizer)
        gpu_locks[gpu_id] = threading.Lock()
        print(f"Pipeline ready on {device}.", flush=True)

    def acquire_pipeline():
        for gpu_id in gpu_ids:
            if gpu_locks[gpu_id].acquire(blocking=False):
                return gpu_id, pipelines[gpu_id], gpu_locks[gpu_id]
        gpu_id = gpu_ids[0]
        gpu_locks[gpu_id].acquire(blocking=True)
        return gpu_id, pipelines[gpu_id], gpu_locks[gpu_id]

    @torch.no_grad()
    def generate(prompt, negative_prompt, num_inference_steps, cfg_scale, height, width, seed):
        if not prompt or not prompt.strip():
            return None
        gpu_id, pipe, lock = acquire_pipeline()
        try:
            device = f"cuda:{gpu_id}"
            print(f"[Request] GPU {gpu_id}: {prompt[:80]}", flush=True)
            image = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or "",
                cfg_scale=cfg_scale,
                height=int(height),
                width=int(width),
                seed=int(seed),
                rand_device=device,
                num_inference_steps=int(num_inference_steps),
            )
            print(f"[Request] GPU {gpu_id}: done", flush=True)
            return image
        finally:
            lock.release()

    with gr.Blocks(title="L2P") as demo:
        gr.Markdown("# L2P Pixel-Space Image Generation")
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(
                    label="Prompt",
                    value="an origami pig on fire in the middle of a dark room with a pentagram on the floor",
                    lines=3,
                )
                negative_prompt = gr.Textbox(label="Negative Prompt", value="", lines=2)
                num_inference_steps = gr.Slider(1, 100, step=1, label="Inference Steps", value=30)
                cfg_scale = gr.Slider(0.1, 10.0, step=0.1, label="CFG Scale", value=2.0)
                height = gr.Slider(256, 1024, step=16, label="Image Height", value=1024)
                width = gr.Slider(256, 1024, step=16, label="Image Width", value=1024)
                seed = gr.Slider(0, 1000000, step=1, label="Seed", value=42)
                btn = gr.Button("Generate", variant="primary")
            with gr.Column(scale=1):
                output_image = gr.Image(label="Generated Image", type="pil")

        btn.click(
            fn=generate,
            inputs=[prompt, negative_prompt, num_inference_steps, cfg_scale, height, width, seed],
            outputs=[output_image],
            api_name="generate",
            concurrency_limit=max(1, len(gpu_ids)),
        )
        gr.Examples(
            examples=[
                ["Young Chinese woman in red Hanfu, intricate embroidery, soft-lit outdoor night background, silhouetted tiered pagoda, colorful distant lights.", "", 30, 2.0, 1024, 1024, 42],
                ["an origami pig on fire in the middle of a dark room with a pentagram on the floor", "", 30, 2.0, 1024, 1024, 42],
            ],
            inputs=[prompt, negative_prompt, num_inference_steps, cfg_scale, height, width, seed],
            label="Prompt Examples",
        )

    demo.queue(default_concurrency_limit=max(1, len(gpu_ids))).launch(
        server_name=os.environ.get("L2P_SERVER_NAME", "0.0.0.0"),
        server_port=env_int("L2P_SERVER_PORT", env_int("PORT", 23231)),
        share=env_bool("L2P_SHARE", False),
    )


if __name__ == "__main__":
    main()
`;

module.exports = {
  requires: {
    bundle: "ai"
  },
  run: [
    {
      when: "{{!exists('app')}}",
      method: "shell.run",
      params: {
        message: [
          "git clone https://github.com/TencentYoutuResearch/T2I-L2P app"
        ]
      }
    },
    {
      method: "fs.write",
      params: {
        path: "app/pinokio_app.py",
        text: PINOKIO_APP
      }
    },
    {
      method: "script.start",
      params: {
        uri: "torch.js",
        params: {
          venv: "env",
          path: "app"
        }
      }
    },
    {
      method: "shell.run",
      params: {
        venv: "env",
        path: "app",
        message: [
          "uv pip install -e . --no-deps",
          "uv pip install gradio transformers imageio imageio[ffmpeg] safetensors einops sentencepiece protobuf modelscope ftfy pandas accelerate peft datasets huggingface_hub hf-xet"
        ]
      }
    }
  ]
}
