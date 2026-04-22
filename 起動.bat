@echo off
chcp 65001 > nul
cd /d "%~dp0.."
echo [AI Shogi] Human vs AI starting...
"C:\Users\KojiFujii\miniconda3\envs\p11\python.exe" -m shogi_ai.main
pause
