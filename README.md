# Ethan CLI Kit

A small, local-first kit that puts a local model behind Google's open-source Gemini CLI, with a thermal guard so it
runs on modest hardware without cooking it. Fork it, swap the model and tools, and make your own CLI.

## Values
People matter to each other, to the Earth, and to everything we are made of, from the whole universe down to atoms
and smaller. Build things that look after all of it: safe, honest, useful, and kind. Do no harm.

## What is here
- `bridge/` translates Gemini CLI's API to a local OpenAI-style model server, with tool-call repair.
- `tools/thermal_guard.py` freezes the model when the machine runs hot or low on RAM and resumes it when cool.
- `bin/ethan-kit` starts the model server, bridge and guard, then Gemini CLI. Put a file named `STOP` in the kit
  folder and it refuses to start; that is the owner's kill switch.

## Run it
Needs Gemini CLI (`npm i -g @google/gemini-cli`), llama.cpp's `llama-server`, and a GGUF model you downloaded yourself
(respect its licence). `KIT_MODEL=/path/model.gguf bin/ethan-kit`.
Pick the model to fit your hardware: 8 GB+ GPU can try a ~20B mixture-of-experts model; a plain laptop should use a
1-4B model on CPU. Tool calling is only reliable on larger models, so expect less from small ones.

## Contributing
Forks are welcome and encouraged. Pull requests are reviewed by the maintainer and merged only if tests pass.
Report security problems privately (see SECURITY.md). Nothing here collects data; keep it that way.
