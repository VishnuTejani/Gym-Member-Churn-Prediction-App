# Gym member churn prediction

A Streamlit app that estimates whether a gym member will cancel. The model uses logistic regression trained on **600 simulated memberships**. The dashboard lets you explore the simulated data and compare membership plans.

## What changes when the gym flags more members?

The app flags a member as high risk at a predicted probability of 30%. The training report uses the classifier’s default decision rule, which uses a 50% cutoff for this comparison. Both rows below use the same 120 test members, including 37 churn cases.

| Alert threshold | Churn cases caught | Churn cases missed | False alarms | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50% | 25 | 12 | 13 | 65.8% | 67.6% |
| 30% | 33 | 4 | 23 | 58.9% | 89.2% |

Lowering the threshold caught **8 more churn cases** and added **10 false alarms**. In a retention campaign, staff would need to contact 18 more members to reach those 8 additional cases. These results describe the simulation only.

## Run locally

From the repository folder, with a Python virtual environment active, run the following commands.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app generates the dataset, trains the model, saves it and runs two prediction checks on startup. A fresh training run writes `gym_members.csv` and `gym_churn_model.joblib` in the app folder. The terminal shows precision, recall, F1 and the confusion matrix.

## Try two examples

Open **Check a member**, set the age to 25 and the monthly fee to ₹1,200, then select **Predict Churn Risk** for each case.

| Visits per week | Months active | Expected risk label |
| ---: | ---: | --- |
| 0 | 1 | High |
| 6 | 24 | Low |

Open **Gym overview** to inspect the churn rate and the underlying member records.

## Reproduce the comparison

Run `python threshold_check.py` after installing the dependencies. The script recreates the simulated data and the stratified 80/20 split with seed 42. It scores both thresholds on the same predictions. The table above was reproduced with scikit-learn 1.8.0.

The simulation uses weekly visits and months active to set churn probability. Age and fee are included as model inputs, but the simulation does not use them to generate cancellations. Differences between fee groups can therefore arise by chance.
