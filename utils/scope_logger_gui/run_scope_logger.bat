@echo off
REM Double-click to start the Scope Logger (needs Python 3 from python.org).
cd /d "%~dp0"
python scope_logger_gui.py %*
if errorlevel 1 py scope_logger_gui.py %*
if errorlevel 1 pause
