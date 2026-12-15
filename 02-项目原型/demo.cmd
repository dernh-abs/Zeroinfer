@echo off
chcp 936 >nul
title ZeroInfer 演示 · 每步跑完按任意键继续，方便截图
cd /d "%~dp0"

set "PYTHONIOENCODING=gbk"
rem 模型配置不内置默认：复制 zeroinfer.env.example 为 zeroinfer.env 填写模型名/地址/Key，脚本会自动读取
if not exist "%~dp0zeroinfer.env" (
  echo [!] 未找到 zeroinfer.env：需要老师模型的步骤会跳过老师或走离线。
  echo     复制 zeroinfer.env.example 为 zeroinfer.env 填好即可。
  echo.
)

rem ── 定位 Python ────────────────────────────────────────────
rem 顺序很重要：WindowsApps 下的 python.exe 是应用商店存根，
rem 看着能跑但没有任何依赖，必须排在最后。
set "PY="
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%USERPROFILE%\.workbuddy\binaries\python\envs\default\Scripts\python.exe" set "PY=%USERPROFILE%\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
if not defined PY for /d %%D in ("%LOCALAPPDATA%\Python\pythoncore-*") do if not defined PY if exist "%%D\python.exe" set "PY=%%D\python.exe"
if not defined PY for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do if not defined PY if exist "%%D\python.exe" set "PY=%%D\python.exe"
if not defined PY for /f "delims=" %%I in ('where python.exe 2^>nul') do if not defined PY set "PY=%%I"

if not defined PY (
  echo [x] 找不到 Python。
  echo     装一个：https://www.python.org/downloads/  记得勾选 Add to PATH
  pause
  exit /b 1
)

rem ── 依赖自检 ───────────────────────────────────────────────
"%PY%" -c "import jieba, sklearn, numpy" >nul 2>&1
if errorlevel 1 (
  echo [x] 当前 Python 缺少依赖：jieba / scikit-learn / numpy
  echo.
  echo     Python: %PY%
  echo.
  echo     两条路：
  echo       1. 用 WorkBuddy 托管环境（已装好依赖，路径见下）
  echo          %%USERPROFILE%%\.workbuddy\binaries\python\envs\default\Scripts\python.exe
  echo       2. 自己装依赖：
  echo          "%PY%" -m pip install jieba scikit-learn numpy
  echo.
  echo     注意：本机 PyPI 直连常超时，建议换镜像：
  echo          "%PY%" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple jieba scikit-learn numpy
  echo.
  pause
  exit /b 1
)

echo [i] 使用 Python: %PY%
echo.

rem ── 1/5 可行性检测 ─────────────────────────────────────────
echo ============================================================
echo  [1/5] check  可行性检测：这个任务能不能固化成规则代码
echo  截图要点：老师自一致性 / 老师准确率 / 逻辑回归基线 / 结论
echo ============================================================
"%PY%" -X utf8 -m zeroinfer.cli check ..\04-数据\tickets.jsonl --label-field label --sample 120
echo.
pause
cls

rem ── 2/5 规则提取 ───────────────────────────────────────────
echo ============================================================
echo  [2/5] fit  规则提取：产出零依赖的 rules.py
echo  截图要点：五个步骤 / 候选规则数 / 直出率与准确率
echo ============================================================
"%PY%" -X utf8 -m zeroinfer.cli fit ..\04-数据\tickets.jsonl --label-field label --task "电商工单分类" --save-split ..\04-数据\split --out rules_tickets.py
echo.
pause
cls

rem ── 3/5 评估 ───────────────────────────────────────────────
echo ============================================================
echo  [3/5] eval  在独立测试集上评估
echo  截图要点：直出率 / 直出准确率 / P50-P99 延迟 / 混淆矩阵
echo ============================================================
"%PY%" -X utf8 -m zeroinfer.cli eval rules_tickets.py --test ..\04-数据\split\test.jsonl --confusion
echo.
pause
cls

rem ── 4/5 审查规则 ───────────────────────────────────────────
echo ============================================================
echo  [4/5] inspect  逐条审查规则 —— 这是代码，不是模型
echo  截图要点：准确率 / 覆盖 / 置信下界 / 条件表达式
echo ============================================================
"%PY%" -X utf8 -m zeroinfer.cli inspect rules_tickets.py
echo.
pause
cls

rem ── 5/5 单条规则 + 产物自测 ────────────────────────────────
echo ============================================================
echo  [5/5] inspect --rule  单条规则详情与覆盖样本
echo ============================================================
"%PY%" -X utf8 -m zeroinfer.cli inspect rules_tickets.py --rule R01 --test ..\04-数据\split\test.jsonl
echo.
echo ------------------------------------------------------------
echo  产物自测：直接运行生成的 rules.py（零依赖）
echo ------------------------------------------------------------
"%PY%" -X utf8 rules_tickets.py
echo.
pause
cls

echo ============================================================
echo  演示结束。截图存到 03-演示素材\screenshots\
echo  清单见 03-演示素材\截图清单.md
echo ============================================================
pause
