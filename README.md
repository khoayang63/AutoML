# Basic AutoML (Streamlit)

Upload a CSV, select the target column, and the app will run PyCaret AutoML and let you download the trained model.

## Setup (Conda / Windows PowerShell)

```powershell
cd c:\Users\OS\Desktop\automl
conda activate <your_env_name>
# If needed:
# pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py
```

## Notes

- The trained artifact is saved via `pycaret.save_model(...)` and downloaded as a `.pkl`.
- Task type is inferred:
  - numeric targets with >20 unique values -> regression
  - otherwise -> classification

