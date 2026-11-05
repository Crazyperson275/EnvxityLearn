@echo off
rem Builds the BallPredTracker A/B + bench test against the prebuilt rsbridge.lib.
rem Must be run from the repo root: tests\build_ball_pred_test.bat

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

if not exist out mkdir out

cl /nologo /std:c++20 /EHsc /O2 /MD /Fo:out\ ^
  tests\ball_pred_test.cpp sim\rocketsim\Arena.cpp sim\rocketsim\Math.cpp sim\rocketsim\MathTypes.cpp sim\rocketsim\GameEventTracker.cpp sim\rocketsim\BallPredTracker.cpp ^
  /Fe:out\ball_pred_test.exe ^
  /link out\build\x64-RelWithDebInfo\cargo\release\rsbridge.lib ntdll.lib userenv.lib ws2_32.lib dbghelp.lib
