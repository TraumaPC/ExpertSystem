@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=python"
where python >nul 2>nul
if errorlevel 1 (
    if exist "C:\Users\peace\AppData\Local\Programs\Python\Python311\python.exe" (
        set "PYTHON_EXE=C:\Users\peace\AppData\Local\Programs\Python\Python311\python.exe"
    ) else (
        set "PYTHON_EXE=py -3"
    )
)

%PYTHON_EXE% -c "import PySide6, reportlab, SimpleITK, torch, numpy, pandas, scipy, skimage" >nul 2>nul
if errorlevel 1 (
    %PYTHON_EXE% -c "print('Installing dependencies...')"
    %PYTHON_EXE% -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        %PYTHON_EXE% -c "print('Dependency installation failed. See output above.')"
        pause
        exit /b 1
    )
)

%PYTHON_EXE% -c "print('Launching the expert system window...')"
%PYTHON_EXE% -m app.main
if errorlevel 1 (
    %PYTHON_EXE% -c "print('Application exited with an error. See output above.')"
    pause
)
endlocal
