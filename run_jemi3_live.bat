@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"

set PY=python
if exist ".venv\Scripts\python.exe" set PY=".venv\Scripts\python.exe"

echo ============================================================
echo   ジェミ予想3（Jemi Yosou Next） 本番自動購入ランチャー
echo   【重要・二重ロック】
echo   1. buy_sokupat_jemi3.py の DRY_RUN = False への変更が必要です
echo   2. 事前検算確認後に YES と入力した場合のみ --execute 実行します
echo ============================================================
echo   [1] 主力（EV厳選ワイド＋3連複7頭12点F）
echo   [2] EV厳選ワイドのみ
echo   [3] WIN5（ミドル最大32点）
echo ============================================================
set /p CHOICE="番号を入力してください (1-3): "

set ARGS=
if "%CHOICE%"=="1" set ARGS=--mode races --buy-mode primary
if "%CHOICE%"=="2" set ARGS=--mode races --buy-mode ev_only
if "%CHOICE%"=="3" set ARGS=--mode win5 --preset middle
if "%ARGS%"=="" (
  echo 無効な選択です。終了します。
  pause
  exit /b 1
)

echo.
echo [事前検算] 対象買い目・合計金額を表示します...
%PY% buy_sokupat_jemi3.py %ARGS% --simulate-only
if errorlevel 1 (
  echo 事前検算で停止しました。安全のため終了します。
  pause
  exit /b 2
)

echo.
set /p CONFIRM="本当に本番購入を実行しますか？ 実行する場合は YES と入力してください: "
if not "%CONFIRM%"=="YES" (
  echo キャンセルしました。購入は実行されていません。
  pause
  exit /b 0
)

%PY% buy_sokupat_jemi3.py %ARGS% --execute
pause
