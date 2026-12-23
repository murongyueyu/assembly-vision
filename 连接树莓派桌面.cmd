@echo off
rem ASCII only: the script folder name is non-ASCII, so locate it with a wildcard.
for /d %%D in ("%~dp0ai_*") do if exist "%%D\pi_desktop\connect_pi_desktop.ps1" set "PS1=%%D\pi_desktop\connect_pi_desktop.ps1"
powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%" %*
if errorlevel 1 pause
