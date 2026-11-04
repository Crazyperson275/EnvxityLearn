@echo off
rem Builds the TimeToBall scan bench against the prebuilt rsbridge.lib.
rem Must be run from the repo root: tests\build_scan_bench.bat

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

if not exist out mkdir out

cl /nologo /std:c++20 /EHsc /O2 /MD /Fo:out\ ^
  tests\timetoball_scan_bench.cpp sim\rocketsim\Math.cpp sim\rocketsim\MathTypes.cpp ^
  /Fe:out\timetoball_scan_bench.exe
