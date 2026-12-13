@echo off
REM Starts the desktop app. Start the LLM and TTS servers first.
set VENV=%~dp0..\.venv

title Local Voice Companion
cd /d "%~dp0.."
call "%VENV%\Scripts\activate"
python app.py
pause
