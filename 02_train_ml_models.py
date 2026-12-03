import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

os.makedirs("models", exist_ok=True)
torch.manual_seed(42)
np.random.seed(42)

# 1. Load Physics-Informed Dataset
df = pd.read_csv("data/physics_informed_dataset.csv")

# Input Features (X): 4 Sensor Features + 4 Physics Model Outputs
feature_cols = [
    "Temperature_C", "EC_uS_cm", "TDS_ppm", "Turbidity_NTU",
    "Phy_MAST_C", "Phy_MAGT_C", "Phy_ALT_m", "Phy_PT_m"
]

# Output Targets (Y): 5 Final Parameters to Predict
target_cols = ["Phy_MAST_C", "Phy_MAGT_C", "Phy_ALT_m", "Phy_PT_m", "DMI_ppm"]

X_raw = df[feature_cols].values
Y_raw = df[target_cols].values

# 2. Sliding Window Sequences + Shuffled Train/Test Split
WINDOW_SIZE = 5

def create_sequences(X, Y, window):
    X_seq, Y_seq = [], []
    for i in range(len(X) - window):
        X_seq.append(X[i : i + window])
        Y_seq.append(Y[i + window])
    return np.array(X_seq, dtype=np.float32), np.array(Y_seq, dtype=np.float32)

X_all_3d, Y_all_3d = create_sequences(X_raw, Y_raw, WINDOW_SIZE)
X_train_raw, X_test_raw, Y_train_raw, Y_test_raw = train_test_split(
    X_all_3d, Y_all_3d, test_size=0.2, random_state=42, shuffle=True
)

# Scale using ONLY training data
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

n_train, win, n_feat = X_train_raw.shape
n_test = X_test_raw.shape[0]

X_train_3d = scaler_X.fit_transform(X_train_raw.reshape(-1, n_feat)).reshape(n_train, win, n_feat).astype(np.float32)
X_test_3d = scaler_X.transform(X_test_raw.reshape(-1, n_feat)).reshape(n_test, win, n_feat).astype(np.float32)

Y_train_3d = scaler_Y.fit_transform(Y_train_raw).astype(np.float32)
Y_test_3d = scaler_Y.transform(Y_test_raw).astype(np.float32)

joblib.dump({"scaler_X": scaler_X, "scaler_Y": scaler_Y}, "models/scalers.pkl")

# 2D Flattened for XGBoost
X_train_2d = X_train_3d.reshape(n_train, -1)
X_test_2d = X_test_3d.reshape(n_test, -1)

Y_test_actual = Y_test_raw

# Evaluation Function
def evaluate_model(name, y_true, y_pred_scaled):
    y_pred = scaler_Y.inverse_transform(y_pred_scaled)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"Overall -> MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")
    for i, col in enumerate(target_cols):
        col_r2 = r2_score(y_true[:, i], y_pred[:, i])
        print(f"  {col:12s} R2: {col_r2:.4f}")

# ==========================================
# MODEL 1: XGBoost (Multi-Output)
# ==========================================
xgb_model = MultiOutputRegressor(
    XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
)
xgb_model.fit(X_train_2d, Y_train_3d)
xgb_pred = xgb_model.predict(X_test_2d)
evaluate_model("XGBoost", Y_test_actual, xgb_pred)
joblib.dump(xgb_model, "models/xgb_model.pkl")

# PyTorch DataLoader
train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train_3d), torch.tensor(Y_train_3d)),
    batch_size=8, shuffle=True
)
X_test_t = torch.tensor(X_test_3d)

def train_pytorch_model(model, epochs=150, lr=0.005):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        preds = model(X_test_t).numpy()
    return preds

# ==========================================
# MODEL 2: PyTorch 1D CNN
# ==========================================
class CNN1DModel(nn.Module):
    def __init__(self, n_features, n_outputs):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, 32, kernel_size=2, padding=1)
        self.conv2 = nn.Conv1d(32, 16, kernel_size=2, padding=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Linear(16, 16)
        self.fc2 = nn.Linear(16, n_outputs)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.mean(dim=2)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

cnn_model = CNN1DModel(len(feature_cols), len(target_cols))
cnn_pred = train_pytorch_model(cnn_model)
evaluate_model("PyTorch 1D CNN", Y_test_actual, cnn_pred)
torch.save(cnn_model.state_dict(), "models/cnn_1d_model.pt")

# ==========================================
# MODEL 3: PyTorch LSTM
# ==========================================
class LSTMModel(nn.Module):
    def __init__(self, n_features, n_outputs):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 32, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Linear(32, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, n_outputs)

    def forward(self, x):
        out, _ = self.lstm(x)
        x = self.dropout(out[:, -1, :])
        x = self.relu(self.fc1(x))
        return self.fc2(x)

lstm_model = LSTMModel(len(feature_cols), len(target_cols))
lstm_pred = train_pytorch_model(lstm_model)
evaluate_model("PyTorch LSTM", Y_test_actual, lstm_pred)
torch.save(lstm_model.state_dict(), "models/lstm_model.pt")

print("\nAll 3 models and scalers saved successfully in 'models/' folder!")