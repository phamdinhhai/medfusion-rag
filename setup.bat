@echo off
REM setup.bat — Windows setup script for KS_Project_2
REM Run once to set up the environment

echo === KS_Project_2 Setup ===
echo.

REM 1. Check Python
python --version
if %errorlevel% neq 0 (
    echo ERROR: Python not found. Install Python 3.10+ first.
    exit /b 1
)

REM 2. Create venv if needed
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

REM 3. Activate venv
call venv\Scripts\activate.bat

REM 4. Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM 5. Download NLTK data
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

REM 6. Validate raw data
echo.
echo Validating data files...
python src/pipeline/validate_raw.py

REM 7. Check Qdrant Docker
echo.
echo Checking Qdrant...
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
if %errorlevel% neq 0 (
    echo NOTE: Docker/Qdrant not started. BM25+FAISS fallback will be used.
    echo       To start Qdrant later: docker run -d -p 6333:6333 qdrant/qdrant
) else (
    echo Qdrant started on localhost:6333
)

echo.
echo Setup complete!
echo Next steps:
echo   1. python scripts/run_m1_pipeline.py     (build unified corpus)
echo   2. python scripts/run_m2_bm25_quick.py   (build BM25 index fast)
echo   3. python scripts/run_m2_text_index.py   (build text FAISS index - slow on CPU)
echo   4. See notebooks/kaggle_text_embedding.py for fast GPU indexing on Kaggle
