@echo off
rem Builds the AerialDistanceReward unit tests. Run from repo root: bench\build_aerial_test.bat, then out\aerial_distance_test.exe
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist out\aerial_test mkdir out\aerial_test
cl /nologo /std:c++20 /EHsc /O2 /MD /Fo:out\aerial_test\ ^
  bench\aerial_distance_test.cpp sim\rewards\ZeroSumReward.cpp sim\rocketsim\Arena.cpp sim\rocketsim\Math.cpp sim\rocketsim\MathTypes.cpp sim\rocketsim\GameEventTracker.cpp sim\rocketsim\BallPredTracker.cpp sim\state\GameState.cpp sim\state\Player.cpp sim\state\StateUtil.cpp sim\util\Math.cpp sim\util\ThreadPool.cpp ^
  /Fe:out\aerial_distance_test.exe ^
  /link out\build\x64-RelWithDebInfo\cargo\release\rsbridge.lib ntdll.lib userenv.lib ws2_32.lib dbghelp.lib
