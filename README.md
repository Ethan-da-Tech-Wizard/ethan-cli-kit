# Ethan CLI Kit

A small, local-first kit that puts a local model behind Google's open-source Gemini CLI, with a thermal guard so it
runs on modest hardware without cooking it. Fork it, swap the model and tools, and make your own CLI.

## Values
Everything is connected and worth caring for: people, plants and animals, rocks, oil and plastic, the periodic table
and what is smaller, hardware and AI, the Earth, the universe, and the dimensions and patterns beneath them. Aim for
less unnecessary suffering. Build things that are safe, honest, useful and kind, and do no harm.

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
