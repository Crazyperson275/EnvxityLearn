@echo off
rem Rebuilds the _sim python module with the existing CMake build dir.
rem Must be run from the repo root: tests\build_sim.bat

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cmake --build out\build\x64-RelWithDebInfo --target _sim
