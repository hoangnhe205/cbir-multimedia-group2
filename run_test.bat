@echo off
cd /d "%~dp0"

if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
) else if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

:menu
cls
echo ============================================
echo       CBIR NHOM 2 - CHAY KIEM THU (TEST)
echo ============================================
echo   1. Test phan Trang (Utils + HSV)
echo   2. Test phan Mai   (LBP + HOG + Fusion)
echo   3. Test phan Son   (Rocchio + Evaluation)
echo   4. Test phan Khanh (FAISS Indexing)
echo   5. Test giao dien  (UI AC03)
echo   6. Chay TAT CA test
echo   0. Thoat
echo ============================================
set /p choice=Nhap so (0-6) roi bam Enter: 

if "%choice%"=="1" python -m unittest tests/test_trang_utils_color.py -v
if "%choice%"=="2" python -m unittest tests/test_mai_texture_shape_fusion.py -v
if "%choice%"=="3" python -m unittest tests/test_son_rocchio_eval.py -v
if "%choice%"=="4" python -m unittest tests/test_khanh_indexing.py -v
if "%choice%"=="5" python -m unittest tests/test_ui_ac03.py -v
if "%choice%"=="6" python -m unittest discover -s tests -v
if "%choice%"=="0" exit /b

echo.
pause
goto menu