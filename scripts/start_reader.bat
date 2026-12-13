@echo off
REM Global "read my selection aloud" tool (Ctrl+Alt+L Spanish, Ctrl+Alt+K English).
REM Needs the XTTS server running (start_xtts_server.bat).
set VENV=%~dp0..\.venv-tts

title XTTS selection reader
cd /d "%~dp0.."
call "%VENV%\Scripts\activate"
python tts_servers\xtts\reader.py
pause
