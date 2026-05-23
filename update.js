const PINOKIO_APP = require("./install.js").run[1].params.text;

module.exports = {
  run: [
    {
      when: "{{exists('.git')}}",
      method: "shell.run",
      params: {
        message: "git pull"
      }
    },
    {
      when: "{{exists('app')}}",
      method: "shell.run",
      params: {
        path: "app",
        message: "git pull"
      }
    },
    {
      when: "{{exists('app')}}",
      method: "fs.write",
      params: {
        path: "app/pinokio_app.py",
        text: PINOKIO_APP
      }
    },
    {
      when: "{{exists('app')}}",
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
