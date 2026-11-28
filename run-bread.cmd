@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

rem --- Pick the build: the fresh Tauri release build first, then older staging dirs ---
set "BREAD_EXE="
for %%E in (
  "%PROJECT_ROOT%src-tauri\target\release\bread.exe"
  "%PROJECT_ROOT%.build-clips\release\bread.exe"
  "%PROJECT_ROOT%.build-final\release\bread.exe"
  "%PROJECT_ROOT%.build-next\release\bread.exe"
) do if not defined BREAD_EXE if exist "%%~fE" set "BREAD_EXE=%%~fE"
if not defined BREAD_EXE if exist "%LOCALAPPDATA%\Programs\Bread\Bread.exe" set "BREAD_EXE=%LOCALAPPDATA%\Programs\Bread\Bread.exe"

if not defined BREAD_EXE (
  echo Bread is not built yet.
  echo Build it with:  npm run tauri build
  echo or run a development build with:  npm run tauri dev
  pause
  exit /b 1
)

rem --- Python for the analysis worker (3.11+ with worker requirements installed) ---
set "BREAD_PYTHON="
if exist "%PROJECT_ROOT%.venv\Scripts\python.exe" (
  set "BREAD_PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"
) else if exist "%LOCALAPPDATA%\Python\bin\python.exe" (
  set "BREAD_PYTHON=%LOCALAPPDATA%\Python\bin\python.exe"
) else (
  for /d %%P in ("%LOCALAPPDATA%\Programs\Python\Python*") do if exist "%%~fP\python.exe" set "BREAD_PYTHON=%%~fP\python.exe"
)
if not defined BREAD_PYTHON (
  echo Python 3.11+ was not found. Install Python or set BREAD_PYTHON to its python.exe.
  pause
  exit /b 1
)

rem --- Local data, models and caches (no downloads at runtime) ---
set "BREAD_DATA_DIR=%PROJECT_ROOT%.runtime\data"
set "BREAD_MODELS_DIR=%PROJECT_ROOT%.models"
for %%E in ("%BREAD_EXE%") do set "BREAD_NLTK_DATA=%%~dpEworker\nltk_data"
if not exist "%BREAD_NLTK_DATA%" set "BREAD_NLTK_DATA=%PROJECT_ROOT%worker\nltk_data"
set "BREAD_TRANSCRIPT_CACHE=%PROJECT_ROOT%.runtime\temp\bread-transcripts"

if not exist "%BREAD_DATA_DIR%" mkdir "%BREAD_DATA_DIR%"
if not exist "%BREAD_TRANSCRIPT_CACHE%" mkdir "%BREAD_TRANSCRIPT_CACHE%"

start "Bread" "%BREAD_EXE%"
endlocal
