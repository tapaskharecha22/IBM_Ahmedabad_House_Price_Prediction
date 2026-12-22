# Ahmedabad house price prediction

Flask website that estimates home prices from locality, area, BHK, bathrooms, floor and age.

## Run (Python 3.9 or newer)
Open this folder in VS Code, PyCharm, Spyder, IDLE or any other IDE, then in its terminal:

    python -m pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5050 in a browser. Use `python3` if `python` is not found.
To print only the model scores: `python model.py`

## Files
- `model.py`: data loading, cleaning, model comparison, prediction
- `app.py`: website routes and input checks
- `templates/index.html`: page design
- `data/ahmedabad.csv`: dataset

## Method
Ridge, random forest and gradient boosting are compared by 5-fold cross-validation on the log of price.
The one with the lowest average error is used. The range shown covers the middle 80% of its past errors.

## Data source and limits
From the PyPI package `india_housing_datasets` 1.0.0 (by Vishal Baghel, MIT license).
The package does not document how the records were collected, so treat them as practice data,
not verified market prices. Mention this in any report.
