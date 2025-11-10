@echo off
title 人脸识别考勤系统
cd /d %~dp0

chcp 936 >nul
echo.
echo ===============================================
echo         启动 MySQL Portable + Python Flask
echo ===============================================

:: -----------------------------
:: 启动 MySQL
:: -----------------------------
echo 正在启动 MySQL...
start "" "%~dp0mysql_portable\bin\mysqld.exe" --defaults-file="%~dp0mysql_portable\my.ini"

:: 等待 5 秒，确保 MySQL 启动
timeout /t 5 >nul

:: -----------------------------
:: 激活 Python 虚拟环境
:: -----------------------------
call venv\Scripts\activate

:: -----------------------------
:: 采集数据
:: -----------------------------
echo.
set /p sid=请输入学号（如2025001）:
set /p sname=请输入姓名（如张三）:
set /p scount=请输入采集样本数（如40）:

python collect_dataset.py --student_no %sid% --name "%sname%" --samples %scount%

:: -----------------------------
:: 训练 Embeddings
:: -----------------------------
echo.
echo 正在训练 Embeddings...
python train_embeddings.py

:: -----------------------------
:: 启动 Flask 服务
:: -----------------------------
echo.
echo 启动 Flask 服务...
start "" http://localhost:5000/
python app.py

pause
