@echo off
rem Builds rsbridge, sim\_sim*.pyd and RLMind.exe (out\build\x64-RelWithDebInfo). Works from any
rem directory; configures on the first run. A running training process locks _sim, stop it first
setlocal
call "%~dp0bench\common.bat"
if errorlevel 1 exit /b 1
pushd "%~dp0"
set "RESULT=0"
if not exist out\build\x64-RelWithDebInfo\build.ninja cmake --preset x64-RelWithDebInfo
if errorlevel 1 set "RESULT=1"
if "%RESULT%"=="0" cmake --build out\build\x64-RelWithDebInfo
if errorlevel 1 set "RESULT=1"
popd
exit /b %RESULT%
