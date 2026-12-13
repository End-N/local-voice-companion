@echo off
REM Starts a local LLM with koboldcpp (OpenAI-compatible API on port 1234).
REM Edit these two paths for your machine. Any OpenAI-compatible server works
REM (LM Studio, llama.cpp server...): just point URL_LLM in .env at it.
set KOBOLD_EXE=C:\path\to\koboldcpp.exe
set MODEL_PATH=C:\path\to\your-model.gguf
REM Layers offloaded to the GPU. Lower it if XTTS needs more VRAM.
set GPU_LAYERS=35

title LLM server (koboldcpp)
"%KOBOLD_EXE%" --model "%MODEL_PATH%" --usecublas --gpulayers %GPU_LAYERS% --contextsize 8192 --port 1234 --flashattention --quantkv 1
pause
