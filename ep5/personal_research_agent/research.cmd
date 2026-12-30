@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
  echo Please create .venv and install requirements.txt. See README.md. 1>&2
  popd
  exit /b 1
)
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -m pra %*
set "rc=%ERRORLEVEL%"
popd
exit /b %rc%
