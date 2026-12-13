@echo off
REM Starts the XTTS v2 streaming server (Spanish / English voice) on port 8001.
REM Set VENV to the virtual environment where you installed tts_servers\xtts\requirements.txt
set VENV=%~dp0..\.venv-tts

title XTTS v2 server
cd /d "%~dp0.."
call "%VENV%\Scripts\activate"
python tts_servers\xtts\server.py
pause
