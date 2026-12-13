# Saudi Arabia Used Cars – Price Prediction & Classification

AI305 – Introduction to Machine Learning · Course Project · Fall 2026
College of Computer & Cyber Sciences, University of Prince Mugrin

**Team:** Jna Omar Alsuhaimi · Janna Ibrahim Alsubaihi · Maria Mohammed Al-Faqeeh

We use 8,248 used-car ads from [syarah.com](https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset) to:

1. **Explore the data** and find its problems (Task 1)
2. **Predict the price** of a car (Task 2, regression)
3. **Predict the gear type and trim level** of a car (Task 3, classification)
4. **Deploy the best models** as a FastAPI web service in a Docker container (Task 4)

---

## Results

| Task | Best model | Test result | Baseline |
|------|-----------|-------------|----------|
| Price (regression) | SVR | R² = 0.838, MAE = 12,849 SAR | MAE = 47,689 SAR |
| Gear type (Automatic / Manual) | MLP | Accuracy = 0.943, macro F1 = 0.886 | Accuracy = 0.857, macro F1 = 0.461 |
| Options (Full / Semi Full / Standard) | MLP | Accuracy = 0.578, macro F1 = 0.558 | Accuracy = 0.400, macro F1 = 0.190 |

Each task compared five models (Linear/Logistic Regression, Decision Tree, Random Forest, SVR/SVM, MLP), tuned with grid search and 5-fold cross-validation. The best model was chosen by cross-validation score.

---

## Repository structure

```
├── data/
│   ├── UsedCarsSA_Unclean_EN.csv        # original dataset (used)
│   ├── train.csv, test.csv              # 80/20 split created in Task 1
│   └── ...                              # other versions from Kaggle (not used)
├── models/
│   ├── best_regression_model.joblib     # Task 2: SVR
│   ├── best_gear_type_model.joblib      # Task 3: MLP (Gear_Type)
│   └── best_options_model.joblib        # Task 3: MLP (Options)
├── Task1_Data_Exploration.ipynb
├── Task2_Price_Prediction.ipynb
├── Task3_Classification_fixed.ipynb
├── results_gear_type.csv, results_options.csv
├── app.py                               # Task 4: FastAPI app
├── preprocess.py                        # same cleaning steps as training
├── test_api.py                          # calls both endpoints
├── Dockerfile
├── .dockerignore
└── requirements.txt
```

---

## Running the notebooks

Run them **in order**. Each one uses what the previous one saved.

```bash
pip install -r requirements.txt
```

1. `Task1_Data_Exploration.ipynb` explores the data and saves `data/train.csv` and `data/test.csv`
2. `Task2_Price_Prediction.ipynb` trains the regression models and saves `models/best_regression_model.joblib`
3. `Task3_Classification_fixed.ipynb` trains the classifiers and saves the two classification models

> The saved models only load with the library versions in `requirements.txt` (scikit-learn 1.9.0, pandas 3.0.3, NumPy 2.4.6).

---

## Running the API (Task 4)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) to be running.

**1. Build the image** (once)

```bash
docker build -t used-cars-api .
```

**2. Run the container**

```bash
docker run -d -p 8000:8000 --name cars-api used-cars-api
```

Wait about 30 seconds for the models to load. Next time, just use `docker start cars-api`.

**3. Open the test page**

Go to **http://localhost:8000/docs**. You can send a car to each route with *Try it out → Execute*.

**4. Test both endpoints from the terminal**

```bash
python test_api.py
```

**5. Show the container logs**

```bash
docker logs cars-api
```

---

## API routes

| Route | Model | Returns |
|-------|-------|---------|
| `GET /` | – | Status and list of routes |
| `POST /predict_price` | SVR (Task 2) | Predicted price in SAR |
| `POST /predict_class?target=Gear_Type` | MLP (Task 3) | Predicted gear type + confidence |
| `POST /predict_class?target=Options` | MLP (Task 3) | Predicted trim level + confidence |

`Engine_Size` and `Mileage` may be left empty (`null`); they are filled the same way as in training. Requests with missing fields are rejected with **HTTP 422**.

### Example request

```json
POST /predict_price
{
  "Make": "Toyota", "Type": "Camry", "Year": 2018,
  "Engine_Size": 2.5, "Mileage": 80000,
  "Origin": "Saudi", "Options": "Full", "Fuel_Type": "Gas",
  "Gear_Type": "Automatic", "Color": "White", "Region": "Riyadh"
}
```

### Example response

```json
{ "Make": "Toyota", "Type": "Camry", "Year": 2018, "predicted_price_SAR": 81600.0 }
```

The same car sent to `/predict_class?target=Gear_Type` returns:

```json
{ "Make": "Toyota", "Type": "Camry", "Year": 2018, "target": "Gear_Type",
  "predicted_class": "Automatic", "confidence": 0.99 }
```
