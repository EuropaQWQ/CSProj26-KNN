@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "STATUS=1"
set "PROJECT_ENV=%CD%\.conda-env"
set "PROJECT_CONDA="

if exist "%CONDA_EXE%" set "PROJECT_CONDA=%CONDA_EXE%"
if not defined PROJECT_CONDA for /f "delims=" %%I in ('where conda.exe 2^>nul') do if not defined PROJECT_CONDA set "PROJECT_CONDA=%%I"
if not defined PROJECT_CONDA for %%I in (
    "%USERPROFILE%\anaconda3\Scripts\conda.exe"
    "%USERPROFILE%\miniconda3\Scripts\conda.exe"
    "%ProgramData%\anaconda3\Scripts\conda.exe"
    "%ProgramData%\miniconda3\Scripts\conda.exe"
) do if not defined PROJECT_CONDA if exist "%%~I" set "PROJECT_CONDA=%%~I"

if not defined PROJECT_CONDA (
    echo Conda was not found. Install Miniconda or Anaconda, or run this file from Anaconda Prompt.
    goto done
)

if not exist "%PROJECT_ENV%\conda-meta\history" (
    "%PROJECT_CONDA%" env create --yes --prefix "%PROJECT_ENV%" --file environment.yml
    if errorlevel 1 goto done
)

"%PROJECT_CONDA%" run --prefix "%PROJECT_ENV%" --no-capture-output python evaluate.py
set "STATUS=%ERRORLEVEL%"

:done
if not "%STATUS%"=="0" echo The project did not finish. See the message above.
popd
if /i not "%~1"=="--no-pause" pause
exit /b %STATUS%
