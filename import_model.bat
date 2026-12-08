@echo off
title LimeRescue Import Model
cd /d "%~dp0"
python import_model.py %*
if errorlevel 1 pause
