@echo off
rem Profile-guided build of sim\_sim*.pyd (see README). Separate build dir, so build.bat is
rem unaffected. A running training process locks _sim, stop it first
setlocal
call "%~dp0bench\common.bat"
if errorlevel 1 exit /b 1
pushd "%~dp0"
set "DIR=out\build\pgo"
set "PY=C:\Users\tyler\AppData\Local\Programs\Python\Python313\python.exe"
set "RESULT=1"
cmake -S . -B %DIR% -G Ninja -DCMAKE_CXX_COMPILER=cl.exe -DCMAKE_BUILD_TYPE=RelWithDebInfo "-DPython_EXECUTABLE=%PY%" -DRLMIND_PGO=gen
if errorlevel 1 goto :done
rem Relink even if nothing changed: another build dir may have written sim\_sim since
del /q sim\_sim*.pyd 2>nul
if exist sim\_sim*.pyd goto :done
cmake --build %DIR% --target _sim
if errorlevel 1 goto :done
del /q %DIR%\*.pgc 2>nul
set "VCPROFILE_PATH=%CD%\%DIR%"
"%PY%" bench\pgo_workload.py
if errorlevel 1 goto :done
if not exist %DIR%\*.pgc (echo No profile was recorded & goto :done)
cmake -S . -B %DIR% -DRLMIND_PGO=use
if errorlevel 1 goto :done
del /q sim\_sim*.pyd
cmake --build %DIR% --target _sim
if errorlevel 1 goto :done
set "RESULT=0"
:done
if "%RESULT%"=="1" echo PGO build FAILED, run build.bat for a normal module
popd
exit /b %RESULT%
