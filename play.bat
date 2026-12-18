@echo off
rem Play a best of 3 against the trained fighter on Windows: play.bat <your Minecraft name> [best|late|middle|early]
rem It runs play.ps1, which does the work. Bypass lets that script run in a folder downloaded as a zip.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0play.ps1" %*
exit /b %ERRORLEVEL%
