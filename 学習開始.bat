@echo off
chcp 65001 > nul
cd /d "%~dp0.."
echo [AI Shogi] Self-play training started. Press Ctrl+C to stop and save.
"C:\Users\KojiFujii\miniconda3\envs\p11\python.exe" -m shogi_ai.train
pause
