Modelfiles for the derived model tags the app uses by default. Each one pins `num_ctx` and
`num_gpu`, so the VRAM a model takes is the same on every API path (native and OpenAI-compatible).
`make models` pulls the base models and runs `ollama create` for each file here; the tag name is the
file name without `.Modelfile`, with `:latest`.

A derived tag hides the model family from anything that goes by the name. PydanticAI's Ollama
provider picks its model profile (schema handling, streaming quirks) from the name's prefix, so
`DERIVED_TAG_BASES` in `src/slop_academy/llm.py` maps each tag here to its `FROM` model and the
`pydantic-ai` engine and the judge are profiled as that base model. Adding a Modelfile means adding
its entry there too; a unit test fails until the two match.
