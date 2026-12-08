@echo off
title LimeRescue Export Model
cd /d "%~dp0"
python export_model.py %*
if errorlevel 1 pause
