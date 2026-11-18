@echo off
rem Builds the TimeToPos accuracy/speed bench. Run from repo root: bench\build_ttp_bench.bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist out mkdir out
cl /nologo /std:c++20 /EHsc /O2 /MD /Fo:out\ ^
  bench\ttp_bench.cpp sim\rocketsim\Arena.cpp sim\rocketsim\Math.cpp sim\rocketsim\MathTypes.cpp sim\rocketsim\GameEventTracker.cpp sim\rocketsim\BallPredTracker.cpp sim/state/GameState.cpp sim/state/Player.cpp sim/state/StateUtil.cpp sim/util/Math.cpp sim/util/ThreadPool.cpp ^
  /Fe:out\ttp_bench.exe ^
  /link out\build\x64-RelWithDebInfo\cargo\release\rsbridge.lib ntdll.lib userenv.lib ws2_32.lib dbghelp.lib
