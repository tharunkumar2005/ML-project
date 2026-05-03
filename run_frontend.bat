@echo off
cd /d "%~dp0frontend"
cmd /c npm.cmd install
cmd /c npm.cmd run dev

