# Crime Risk Prediction

Predicts whether an Indian state falls into a **low, medium or high** band for
cognizable crime rate, using four socio-economic indicators: unemployment
rate, overall literacy, male literacy and female literacy. A Streamlit app
serves the trained model.

A PES University course project.

## Data

| Source | What |
|---|---|
| NCRB *Crime in India 2022*, Table 1A.1 | Rate of cognizable IPC crimes per lakh population, by state |
| Unemployment in India dataset | State unemployment rate, averaged per state |
| State literacy rates | Overall, male and female literacy |

Joining the sources on normalised state names leaves **28 states**. The
target splits states into three equal-sized bands by crime-rate rank.

## Model

- `StandardScaler` → `RandomForestClassifier` (300 trees)
- Stratified 80/20 train/test split, plus 3-fold cross-validation

## Results

| Evaluation | Accuracy |
|---|---|
| 3-fold cross-validation | 46.7% ± 6.5% |
| Held-out test set (6 states) | 33.3% |
| Chance level (3 balanced classes) | 33.3% |

**Takeaway:** these four indicators carry only a weak signal about state crime
rates. With 28 samples, any single split is very noisy, so cross-validation is
the more reliable number. Reported crime also depends on policing and
reporting rates, which these features don't capture. More states or district-level
data would be needed to say anything stronger.

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Enter the four indicators and the app returns a risk band. `model.pkl` and
`scaler.pkl` are the trained artifacts from `crime_risk_model.ipynb`.

## Files

| File | Purpose |
|---|---|
| `crime_risk_model.ipynb` | Data cleaning, merging, training and evaluation |
| `app.py` | Streamlit front end |
| `model.pkl`, `scaler.pkl` | Trained model and fitted scaler |
