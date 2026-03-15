import pandas as pd

import geodata

import rasterio

import os
print(os.getcwd())

import os

# Set working directory to where the script is located
os.chdir(os.path.dirname(os.path.abspath(__file__)))

df_data = pd.read_csv("./data.csv")

#df_data

df_devices = pd.read_csv("./devices.csv")

import os
import glob
import rasterio
import pandas as pd
import numpy as np

# --- 1. Load your devices ---
# df_devices must have columns: ['deviceId', 'latitude', 'longitude']
# Example: df_devices = pd.read_csv("devices.csv")
"""
# --- 2. Path to .tif files ---
tif_folder = "./tif_folder"
tif_files = glob.glob(os.path.join(tif_folder, "*.tif"))

# --- 3. Organize files by month ---
files_by_month = {}
for f in tif_files:
    base = os.path.basename(f)
    # expects YYYY-MM.tif at the end
    year_month = base.split("_")[-1].replace(".tif", "")
    year, month = year_month.split("-")
    files_by_month.setdefault(month, []).append(f)

# --- 4. Prepare device coordinates once ---
coords = [(lon, lat) for lat, lon in zip(df_devices['latitude'], df_devices['longitude'])]

# --- 5. Iterate over months, sample all devices at once ---
records = []

for month, month_files in files_by_month.items():
    temp_matrix = []

    # sample all devices for each year file
    for f in month_files:
        with rasterio.open(f) as src:
            # sample returns array of shape (num_devices, 1)
            vals = [v[0] for v in src.sample(coords)]
            # handle nodata values
            vals = [np.nan if v == src.nodata else v for v in vals]
            temp_matrix.append(vals)

    # convert to numpy array: shape (num_years, num_devices)
    temp_matrix = np.array(temp_matrix)

    # average across years (axis=0 → per device)
    avg_per_device = np.nanmean(temp_matrix, axis=0)

    # store results
    for device_id, avg_temp in zip(df_devices['deviceId'], avg_per_device):
        records.append({
            "deviceId": device_id,
            "month": int(month),
            "avg_temp": avg_temp / 10  # convert if WorldClim x10
        })

# --- 6. Convert to DataFrame ---
df_avg = pd.DataFrame(records)
df_avg = df_avg.sort_values(['deviceId', 'month'])

# --- 7. Save result ---
df_avg.to_csv("device_monthly_avg_temp_optimized.csv", index=False)
"""
#print(df_avg.head())

import pandas as pd
import numpy as np

# --- 1. Load your devices ---
# df_devices must have columns: ['deviceId', 'latitude', 'longitude']
# Example:
# df_devices = pd.read_csv("devices.csv")

# --- 2. Hardcoded monthly average temperatures (Jan → Dec) ---
monthly_avg_temps = [
    0.06014407053589821, 0.2374618500471115, 0.472974568605423, 0.8363305330276489,
    1.3236948251724243, 1.8648431301116943, 1.971360206604004, 1.977919578552246,
    1.5302542448043823, 1.0767288208007812, 0.4828008711338043, 0.12253813445568085
]

# --- 3. Generate monthly avg temps for all devices ---
records = []

for idx, row in df_devices.iterrows():
    device_id = row["deviceId"]
    lat = row["latitude"]
    lon = row["longitude"]

    for month_idx, avg_temp in enumerate(monthly_avg_temps, start=1):  # month 1 → Jan
        records.append({
            "deviceId": device_id,
            "month": month_idx,
            "avg_temp": avg_temp,
            "latitude": lat,
            "longitude": lon
        })

# --- 4. Convert to DataFrame ---
df_avg = pd.DataFrame(records)
df_avg = df_avg.sort_values(['deviceId', 'month']).reset_index(drop=True)

# --- 5. Optional: save to CSV ---
# df_avg.to_csv("device_monthly_avg_hardcoded.csv", index=False)

#print(df_avg.head(15))


from astral import LocationInfo
from astral.sun import daylight
import pandas as pd

def avg_daylight_hours(lat, lon, month):
    year = 2024
    location = LocationInfo(latitude=lat, longitude=lon)
    day = 15  # middle of the month

    # daylight now returns (sunrise, sunset)
    sunrise, sunset = daylight(location.observer, date=pd.Timestamp(year, month, day))
    
    daylight_hours = (sunset - sunrise).seconds / 3600
    return daylight_hours

# Apply the daylight function to each row
df_avg['daylight_hours'] = df_avg.apply(
    lambda row: avg_daylight_hours(row['latitude'], row['longitude'], row['month']),
    axis=1
)

#print(df_avg.head())

# Ensure Timedate is datetime
df_data['timedate'] = pd.to_datetime(df_data['timedate'])

# Extract month from timestamp
df_data['month'] = df_data['timedate'].dt.month


# Merge telemetry with device monthly averages
df_merged = df_data.merge(
    df_avg,               # climate + daylight
    on=['deviceId', 'month'],  # join on device + month
    how='left'            # keep all telemetry rows
)

#print(df_merged.head())


import pandas as pd
import numpy as np

df = df_merged   # <-- NO .copy()

# -----------------------------
# 1. Timestamp
# -----------------------------
df['timedate'] = pd.to_datetime(df['timedate'])

# -----------------------------
# 2. Reduce memory
# -----------------------------
float_cols = df.select_dtypes(include=['float64']).columns
df[float_cols] = df[float_cols].astype('float32')

df['deviceId'] = df['deviceId'].astype('category')
df['period'] = df['period'].astype('category')

# -----------------------------
# 3. Create hourly bucket
# -----------------------------
df['hour'] = df['timedate'].dt.floor('h')

# -----------------------------
# 4. Columns
# -----------------------------
telemetry_cols = [
't1','t2','t3','t4','t5','t6','t7',
't8','t9','t10','t11','t12','t13',
'x1','x2'
]

static_cols = [
'period','deviceType','month',
'avg_temp','latitude','longitude','daylight_hours'
]

agg_dict = {c:'mean' for c in telemetry_cols}
agg_dict.update({c:'first' for c in static_cols})

# -----------------------------
# 5. Aggregate
# -----------------------------
df_hourly = (
    df
    .groupby(['deviceId','hour'], observed=True)
    .agg(agg_dict)
    .reset_index()
)

df_hourly.rename(columns={'hour':'timedate'}, inplace=True)

print(df_hourly.head())

import numpy as np

df_hourly["month_sin"] = np.sin(2 * np.pi * (df_hourly["month"] - 3) / 12)

y = df_hourly['x2']

X = df_hourly.drop(columns=['x2','period'])


train_mask = df_hourly['period'] == 'train'
valid_mask = df_hourly['period'] == 'valid'
test_mask  = df_hourly['period'] != 'train'

X_train = X[train_mask]
y_train = y[train_mask]

X_valid = X[valid_mask]
y_valid = y[valid_mask]

X_test  = X[test_mask]
y_test  = y[test_mask]

import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

# -----------------------------
# 1. Features and target
# -----------------------------
y = y_train

X = X_train.drop(columns=['deviceId', 'timedate'])

# Convert categorical features
X['deviceType'] = X['deviceType'].astype('category')
X['month'] = X['month'].astype('category')

# -----------------------------
# 2. Train LightGBM on full data
# -----------------------------
train_data = lgb.Dataset(X, label=y)
"""
params = {
    "objective": "regression",
    "metric": "mae",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "seed": 42
}"""

params={'learning_rate': 0.0901615304509063,
         'num_leaves': 229, 
         'max_depth': 11, 
         'min_data_in_leaf': 90, 
         'feature_fraction': 0.6590375033729956,
         'bagging_fraction': 0.9732720748378845,
         'bagging_freq': 7,
         'lambda_l1': 2.4836727756396115,
         'lambda_l2': 1.6142017178599066}

model = lgb.train(
    params,
    train_data,
    num_boost_round=500,  # reduce if memory is tight
    #verbose_eval=50 if hasattr(lgb, '__version__') else None
)

# -----------------------------
# 3. Predict on the same dataset (or new unseen data)
# -----------------------------
preds = model.predict(X)

# Optional: check training MAE
mae_train = mean_absolute_error(y, preds)
print("Training MAE:", mae_train)

X_test=X_test.drop(columns=['deviceId', 'timedate'])
#X_valid=X_valid.drop(columns=['deviceId', 'timedate'])


X_test['deviceType'] = X_test['deviceType'].astype('category')
X_test['month'] = X_test['month'].astype('category')
#test_data = lgb.Dataset(X_test)
print(X_test)

preds=model.predict(X_test)

"""
import lightgbm as lgb
import optuna
from sklearn.metrics import mean_absolute_error

# -----------------------------
# 1. Temporal split inside training set
# -----------------------------
# Train: Oct 2024 → Jan 2025
# Validation: Feb 2025 → Apr 2025 (last 3 months of training)

train_idx = (X_train['timedate'] >= "2024-10-01") & (X_train['timedate'] < "2025-02-01")
valid_idx = (X_train['timedate'] >= "2025-02-01") & (X_train['timedate'] <= "2025-04-30")

X_train_split = X_train.loc[train_idx].drop(columns=['deviceId','timedate'])
X_valid_split = X_train.loc[valid_idx].drop(columns=['deviceId','timedate'])

y_train_split = y_train.loc[train_idx]
y_valid_split = y_train.loc[valid_idx]

# Convert categorical features
for df in [X_train_split, X_valid_split]:
    df['deviceType'] = df['deviceType'].astype('category')
    df['month'] = df['month'].astype('category')

# -----------------------------
# 2. Define Optuna objective
# -----------------------------
def objective(trial):
    params = {
        "objective": "regression",
        "metric": "mae",
        "boosting_type": "gbdt",
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
        "num_leaves": trial.suggest_int("num_leaves", 16, 256),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 200),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
        "lambda_l1": trial.suggest_float("lambda_l1", 0, 5),
        "lambda_l2": trial.suggest_float("lambda_l2", 0, 5),
        "seed": 42
    }

    train_data = lgb.Dataset(X_train_split, label=y_train_split)
    valid_data = lgb.Dataset(X_valid_split, label=y_valid_split)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[valid_data],
        callbacks=[lgb.early_stopping(50)],
        #verbose_eval=False
    )

    preds_val = model.predict(X_valid_split)
    mae = mean_absolute_error(y_valid_split, preds_val)
    return mae

# -----------------------------
# 3. Run Optuna tuning (10 trials)
# -----------------------------
study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=30)

print("Best MAE:", study.best_value)
print("Best parameters:", study.best_params)

# -----------------------------
# 4. Train final model on full training set (Oct → Apr)
# -----------------------------
best_params = study.best_params
best_params["objective"] = "regression"
best_params["metric"] = "mae"

X_train_full = X_train.drop(columns=['deviceId','timedate'])
X_train_full['deviceType'] = X_train_full['deviceType'].astype('category')
X_train_full['month'] = X_train_full['month'].astype('category')

train_data_full = lgb.Dataset(X_train_full, label=y_train)

final_model = lgb.train(
    best_params,
    train_data_full,
    num_boost_round=1000
)

# -----------------------------
# 5. Predict on X_test
# -----------------------------
X_test_proc = X_test#.drop(columns=['deviceId','timedate'])
X_test_proc['deviceType'] = X_test_proc['deviceType'].astype('category')
X_test_proc['month'] = X_test_proc['month'].astype('category')

preds = final_model.predict(X_test_proc)"""

# -----------------------------
# 1. Select test subset
# -----------------------------
df_hourly_test = df_hourly[df_hourly['period'] != "train"].copy()

# -----------------------------
# 2. Add predictions to test DataFrame
# -----------------------------

print(preds.shape)
df_hourly_test['x2_pred'] = preds

# -----------------------------
# 3. Group by device and month → monthly average
# -----------------------------
df_monthly = (
    df_hourly_test
    .groupby(['deviceId','month'], observed=False)['x2_pred']
    .mean()
    .reset_index()
)
print(df_monthly.shape)

# -----------------------------
# 4. Add year column and rename for submission
# -----------------------------
df_monthly['year'] = 2025
df_monthly.rename(columns={'x2_pred':'prediction'}, inplace=True)

# Rearrange columns
df_monthly = df_monthly[['deviceId', 'year', 'month', 'prediction']]

# -----------------------------
# 5. Save CSV
# -----------------------------

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline_sub.csv")
df_monthly.to_csv(output_path, index=False)
print("CSV saved at:", output_path)
#df_monthly.to_csv("pipeline_sub.csv", index=False)


print("Saving CSV to:", os.path.join(os.getcwd(), "pipeline_sub.csv"))

print(df_monthly.head())

