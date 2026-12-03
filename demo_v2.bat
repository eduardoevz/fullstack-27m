@echo off
rem Demo del modelo v2 final (Fase 11): continua tu codigo o rellena el hueco donde pongas <CURSOR>.
rem Escribe codigo y termina con una linea que solo tenga un punto (.)
cd /d "%~dp0"
title Demo fullstack-27m v2
if exist "release\fullstack-27m-v2.pt" (
    python src\cli.py --config config\nexora_release.json --ckpt release\fullstack-27m-v2.pt
) else if exist "C:\llm-fullstack-data\checkpoints_v2_long_c_hitos\hito-0018310.pt" (
    python src\cli.py --config config\model_v2_long_c.json --ckpt C:\llm-fullstack-data\checkpoints_v2_long_c_hitos\hito-0018310.pt
) else (
    echo No se encontraron los pesos del modelo en release\fullstack-27m-v2.pt.
    echo Descargalos primero desde GitHub Releases con: python src\fetch_release.py
)
pause
