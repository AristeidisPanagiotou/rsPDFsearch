@echo off
REM Launch the monolith visibly (CPU-rendered UI; no GPU backend to force).
set PDFSEARCH_SHOW_ON_START=1
start "" "%~dp0..\target\release\pdfsearch.exe"
