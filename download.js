module.exports = {
  run: [
    {
      method: "shell.run",
      params: {
        venv: "env",
        env: {
          DIFFSYNTH_DOWNLOAD_SOURCE: "huggingface",
          DIFFSYNTH_MODEL_BASE_PATH: "./models",
          HF_HOME: "./models/.cache"
        },
        path: "app",
        message: [
          "python pinokio_app.py --download-only"
        ]
      }
    }
  ]
}
