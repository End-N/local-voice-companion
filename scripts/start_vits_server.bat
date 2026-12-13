@echo off
REM Starts the VITS server (Japanese voice) on port 8000.
REM VITS_DIR must be a checkout of a VITS / MoeGoe-style codebase that contains
REM models.py, commons.py, utils.py and text/, plus your config.json and .pth checkpoint.
REM Copy tts_servers\vits\api.py into that folder (see tts_servers\vits\README.md).
set VITS_DIR=%~dp0..\tts_servers\vits\vits-src
set VENV=%~dp0..\.venv-tts

title VITS server
cd /d "%VITS_DIR%"
call "%VENV%\Scripts\activate"
python api.py
pause
