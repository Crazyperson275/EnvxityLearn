@echo off
rem Builds the AerialDistanceReward unit tests. Run from repo root: bench\build_aerial_test.bat, then out\aerial_distance_test.exe
call "%~dp0common.bat"
if errorlevel 1 exit /b 1
if not exist out\aerial_test mkdir out\aerial_test
cl /nologo /std:c++20 /EHsc /O2 /MD /Fo:out\aerial_test\ ^
  bench\aerial_distance_test.cpp sim\rewards\ZeroSumReward.cpp %SIM_SOURCES% ^
  /Fe:out\aerial_distance_test.exe ^
  /link %SIM_LIBS%
