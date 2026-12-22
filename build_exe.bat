@echo off
REM Build Scan2Cast into a standalone Windows app (no Python needed to run it).
REM Run this from the folder containing scan2cast.py, inside your virtual environment:
REM     scan2cast_env\Scripts\activate
REM     build_exe.bat

pip install -r requirements-dev.txt || goto :error

pyinstaller --noconfirm --clean --windowed --onedir --name Scan2Cast ^
  --collect-all pyvista ^
  --collect-all pyvistaqt ^
  --collect-all trimesh ^
  --collect-all networkx ^
  --collect-all shapely ^
  --collect-all mapbox_earcut ^
  --collect-all manifold3d ^
  --collect-all edt ^
  --hidden-import scan2cast_core ^
  --hidden-import scan2cast_batch ^
  --hidden-import scan2cast_batch_ui ^
  --hidden-import scan2cast_text ^
  --hidden-import scan2cast_text_ui ^
  --hidden-import scipy.ndimage ^
  --hidden-import scipy.spatial ^
  scan2cast.py || goto :error

copy /y LICENSE.md dist\Scan2Cast\ >nul || goto :error

echo.
echo Done. Your app is in dist\Scan2Cast\Scan2Cast.exe
echo Zip the whole dist\Scan2Cast folder to share it.
pause
exit /b 0

:error
echo.
echo Build failed - see the messages above.
pause
exit /b 1
