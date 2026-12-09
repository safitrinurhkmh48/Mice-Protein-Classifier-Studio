@echo off
setlocal
cd /d "%~dp0"
title Mice Protein Classifier Studio
color 0B

echo ========================================================
echo       MICE PROTEIN CLASSIFIER STUDIO - FINAL REVISI v3.1
echo ========================================================
echo.

where py >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python Launcher (py) tidak ditemukan.
    echo Pastikan Python 3.13 sudah terpasang.
    pause
    exit /b 1
)

py -3.13 --version
if errorlevel 1 (
    echo [ERROR] Python 3.13 tidak ditemukan.
    echo Instal Python 3.13 lalu jalankan file ini kembali.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Membuat virtual environment...
    py -3.13 -m venv .venv
    if errorlevel 1 goto :failed
)

set "PYTHON=.venv\Scripts\python.exe"
echo.
echo [2/3] Memeriksa dan memasang dependensi...
"%PYTHON%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo [3/3] Menjalankan aplikasi Streamlit...
echo Browser akan dibuka otomatis. Biarkan jendela ini tetap terbuka.
echo Untuk menghentikan aplikasi, tekan Ctrl+C di jendela ini.
echo.
"%PYTHON%" -m streamlit run app.py
if errorlevel 1 goto :failed
exit /b 0

:failed
echo.
echo [ERROR] Aplikasi gagal dijalankan. Periksa pesan di atas.
echo Pastikan internet aktif saat instalasi dependensi pertama kali.
pause
exit /b 1
