module.exports = {
  daemon: true,
  run: [
    {
      method: "shell.run",
      params: {
        venv: "env",
        env: {
          DIFFSYNTH_DOWNLOAD_SOURCE: "huggingface",
          DIFFSYNTH_MODEL_BASE_PATH: "./models",
          HF_HOME: "./models/.cache",
          GRADIO_TEMP_DIR: "./tmp/gradio"
        },
        path: "app",
        message: [
          "python pinokio_app.py"
        ],
        on: [{
          event: "/(http:\\/\\/[0-9.:]+)/",
          done: true
        }]
      }
    },
    {
      method: "local.set",
      params: {
        url: "{{input.event[1]}}"
      }
    }
  ]
}
