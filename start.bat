@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo.
  echo 未找到 Python。请先安装 Python 3.10 或更高版本：
  echo https://www.python.org/downloads/
  echo 安装时请勾选 "Add Python to PATH"。
  echo.
  pause
  exit /b 1
)

if not exist config.local.json (
  copy config.local.example.json config.local.json >nul
  echo 已创建 config.local.json。
  echo 填入 DeepSeek API Key 可启用真实模型；留空则使用演示模式。
  echo.
)

python start.py
if errorlevel 1 pause
