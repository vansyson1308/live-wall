@echo off
rem LiveWall Studio: double-click. Changes nothing in Windows and nothing in .venv-desktop.
chcp 65001 >nul
cd /d "%~dp0"
title LiveWall Studio
rem Another Python's own settings would put its packages before those of the studio. Only for this window.
set "PYTHONPATH="
set "PYTHONHOME="
rem Is the environment there, whole, and the one of this version? Offline, about a second. "if errorlevel" would let the
rem negative codes of a Python that cannot start pass, so the number itself is compared.
if not exist ".venv-studio\Scripts\python.exe" goto first
".venv-studio\Scripts\python.exe" -B scripts\setup_studio.py --check
if %errorlevel% equ 0 goto run
echo Bấm một phím để sửa: chỉ những gì thiếu mới phải tải. Hoặc đóng cửa sổ này.
goto setup
:first
echo Máy này chưa cài LiveWall Studio. Cài lần đầu cần mạng, khoảng 140 MB, vài phút.
echo Đóng cửa sổ này nếu chưa muốn cài, hoặc
:setup
pause
where py >nul 2>nul
if errorlevel 1 goto nopython
py -3.11 -c "pass" >nul 2>nul
if %errorlevel% neq 0 goto nopython
py -3.11 scripts\setup_studio.py
if %errorlevel% neq 0 goto end
:run
".venv-studio\Scripts\python.exe" -m livewall studio --menu
goto end
:nopython
echo Chưa có Python 3.11. Tải Python 3.11 bản 64 bit ở python.org, cài xong thì bấm đúp lại Studio.cmd
:end
echo.
pause
