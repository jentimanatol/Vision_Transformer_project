@echo off
title ViT CIFAR-10 (PyTorch) - HW1 Part 2
cd /d %~dp0

if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

echo Activating venv...
call venv\Scripts\activate

echo Installing requirements...
pip install --upgrade pip
pip install -r requirements.txt

echo Starting training...
python train.py

pause
