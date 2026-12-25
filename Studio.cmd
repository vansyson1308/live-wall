@echo off
rem LiveWall Studio: double-click. Changes nothing in Windows and nothing in .venv-desktop.
chcp 65001 >nul
cd /d "%~dp0"
title LiveWall Studio
if exist ".venv-studio\Scripts\python.exe" goto run
echo Máy này chưa cài LiveWall Studio. Cài lần đầu cần mạng, khoảng 140 MB, vài phút.
echo Đóng cửa sổ này nếu chưa muốn cài, hoặc
pause
where py >nul 2>nul
if errorlevel 1 goto nopython
py -3.11 scripts\setup_studio.py
if not exist ".venv-studio\Scripts\python.exe" goto end
:run
".venv-studio\Scripts\python.exe" -m livewall studio --menu
goto end
:nopython
echo Chưa có Python. Tải Python 3.11 bản 64 bit ở python.org, cài xong thì bấm đúp lại Studio.cmd
:end
echo.
pause
