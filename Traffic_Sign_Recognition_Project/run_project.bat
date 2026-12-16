@echo off
if not exist venv (
  python -m venv venv
)
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup complete. Add the GTSRB dataset to dataset\Train and dataset\Test.
echo Then run: python train.py
pause
