Modelfiles for the derived model tags the app uses by default. Each one pins `num_ctx` and
`num_gpu`, so the VRAM a model takes is the same on every API path (native and OpenAI-compatible).
`make models` pulls the base models and runs `ollama create` for each file here; the tag name is the
file name without `.Modelfile`, with `:latest`.
