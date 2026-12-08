@echo off
title LimeRescue Server
cd /d "%~dp0"
echo.
echo  LimeRescue web server
echo  Folder: %CD%
echo  Tip: if uploads fail with "Field required", run:
echo       pip install python-multipart
echo.
python -c "import python_multipart,sys; print('python-multipart: OK')" 2>nul || echo python-multipart: MISSING - run  pip install python-multipart
echo.
python server.py %*
if errorlevel 1 pause
