@echo off
rem Shared by build.bat and the bench build scripts: loads the VS x64 build environment
rem (found with vswhere) and sets the sim sources/libs the bench programs link
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
rem vcvars64 itself calls vswhere by name
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
  echo Visual Studio with the C++ x64 build tools not found
  exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "SIM_SOURCES=sim\rocketsim\Arena.cpp sim\rocketsim\Math.cpp sim\rocketsim\MathTypes.cpp sim\rocketsim\GameEventTracker.cpp sim\rocketsim\BallPredTracker.cpp sim\state\GameState.cpp sim\state\Player.cpp sim\state\StateUtil.cpp sim\util\Math.cpp sim\util\ThreadPool.cpp"
set "SIM_LIBS=out\build\x64-RelWithDebInfo\cargo\release\rsbridge.lib ntdll.lib userenv.lib ws2_32.lib dbghelp.lib"
exit /b 0
