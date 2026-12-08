@echo off
title LimeRescue Trainer
cd /d "%~dp0"
python trainer.py %*
if errorlevel 1 pause
