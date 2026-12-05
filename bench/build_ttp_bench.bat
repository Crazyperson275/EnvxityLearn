@echo off
rem Builds the TimeToPos accuracy/speed bench. Run from repo root: bench\build_ttp_bench.bat
call "%~dp0common.bat"
if errorlevel 1 exit /b 1
if not exist out mkdir out
cl /nologo /std:c++20 /EHsc /O2 /MD /Fo:out\ ^
  bench\ttp_bench.cpp %SIM_SOURCES% ^
  /Fe:out\ttp_bench.exe ^
  /link %SIM_LIBS%
