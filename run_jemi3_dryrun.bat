@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"

set PY=python
if exist ".venv\Scripts\python.exe" set PY=".venv\Scripts\python.exe"

echo ============================================================
echo   ジェミ予想3（Jemi Yosou Next） DRY_RUN（安全テスト）起動
echo   ※購入確定ボタンの直前で必ず停止します（自動決済なし）
echo ============================================================
echo   [1] ブラウザ非起動シミュレーション検算（主力モード）
echo   [2] 即PATドライラン（主力：EV厳選ワイド＋3連複7頭12点F）
echo   [3] 即PATドライラン（EV厳選ワイドのみ）
echo   [4] WIN5 ドライラン（ミドル最大32点）
echo ============================================================
set /p CHOICE="番号を入力してください (1-4): "

if "%CHOICE%"=="1" (
  %PY% buy_sokupat_jemi3.py --mode races --buy-mode primary --simulate-only
) else if "%CHOICE%"=="2" (
  %PY% buy_sokupat_jemi3.py --mode races --buy-mode primary
) else if "%CHOICE%"=="3" (
  %PY% buy_sokupat_jemi3.py --mode races --buy-mode ev_only
) else if "%CHOICE%"=="4" (
  %PY% buy_sokupat_jemi3.py --mode win5 --preset middle
) else (
  echo 無効な選択です。終了します。
)

echo.
echo スクリーンショットは logs\screenshots フォルダへ保存されます。
pause
