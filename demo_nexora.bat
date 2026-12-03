@echo off
rem Nexora: interfaz web local del modelo v2 final (Fase 14). Abre el navegador en http://127.0.0.1:8765
rem Usa primero los pesos portatiles en release\ y si no existen recurre a C:\llm-fullstack-data\.
cd /d "%~dp0"
title Nexora - fullstack-27m v2
if exist "release\fullstack-27m-v2.pt" (
    python -m src.web.server --config config\nexora_release.json --ckpt release\fullstack-27m-v2.pt
) else if exist "C:\llm-fullstack-data\checkpoints_v2_long_c_hitos\hito-0018310.pt" (
    python -m src.web.server --config config\model_v2_long_c.json --ckpt C:\llm-fullstack-data\checkpoints_v2_long_c_hitos\hito-0018310.pt
) else (
    echo No se encontraron los pesos del modelo en release\fullstack-27m-v2.pt.
    echo Descargalos primero desde GitHub Releases con: python src\fetch_release.py
)
pause
