import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt

def generate_multivariate_time_series(n_steps=2000, n_features=5, seed=42):
    np.random.seed(seed)
    t = np.arange(n_steps)
    data = []
    for i in range(n_features):
        trend = 0.01 * t
        seasonal = np.sin(2 * np.pi * t / (20 + i * 5))
        noise = np.random.normal(scale=0.3, size=n_steps)
        series = trend + seasonal + noise
        data.append(series)
    return np.stack(data, axis=1)

def create_sequences(data, seq_length=30, horizon=1):
    X, y = [], []
    for i in range(len(data) - seq_length - horizon):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length:i + seq_length + horizon, 0])
    return np.array(X), np.array(y)

class SelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.scale = embed_dim ** 0.5

    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        weights = F.softmax(scores, dim=-1)
        attended = torch.matmul(weights, V)
        return attended, weights

class AttentionForecastModel(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.attention = SelfAttention(hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_out, attn_weights = self.attention(lstm_out)
        context = attn_out.mean(dim=1)
        output = self.fc(context)
        return output.squeeze(), attn_weights

def train_model(model, dataloader, epochs=20, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for X, y in dataloader:
            optimizer.zero_grad()
            preds, _ = model(X)
            loss = criterion(preds, y.squeeze())
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(dataloader):.4f}")

def evaluate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return rmse, mae

def arima_baseline(series, train_size):
    train = series[:train_size]
    test = series[train_size:]
    model = ARIMA(train, order=(5, 1, 0))
    fitted = model.fit()
    forecast = fitted.forecast(steps=len(test))
    return test, forecast

def visualize_attention(attention_weights):
    avg_weights = attention_weights.mean(axis=0)
    plt.figure(figsize=(8, 4))
    plt.imshow(avg_weights, aspect="auto", cmap="viridis")
    plt.colorbar()
    plt.xlabel("Past Time Steps")
    plt.ylabel("Query Time Steps")
    plt.tight_layout()
    plt.show()

def main():
    data = generate_multivariate_time_series()
    X, y = create_sequences(data)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    model = AttentionForecastModel(input_dim=X.shape[2], hidden_dim=64)
    train_model(model, train_loader)
    model.eval()
    with torch.no_grad():
        preds, attn_weights = model(X_test)
    rmse_nn, mae_nn = evaluate_metrics(y_test.numpy().flatten(), preds.numpy().flatten())
    print("Neural Model Performance")
    print(f"RMSE: {rmse_nn:.4f}")
    print(f"MAE : {mae_nn:.4f}")
    arima_true, arima_pred = arima_baseline(data[:, 0], train_size=int(0.8 * len(data)))
    rmse_arima, mae_arima = evaluate_metrics(arima_true, arima_pred)
    print("ARIMA Baseline Performance")
    print(f"RMSE: {rmse_arima:.4f}")
    print(f"MAE : {mae_arima:.4f}")
    visualize_attention(attn_weights.numpy())

if __name__ == "__main__":
    main()
