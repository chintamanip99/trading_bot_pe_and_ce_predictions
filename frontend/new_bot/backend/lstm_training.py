import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import talib
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

# Constants
LOOKBACK = 5
TARGET_LOOKAHEAD = 1
EMA_PERIOD = 2
ALPHA = 2 / (EMA_PERIOD + 1)

def fetch_historical_data():
    end_time = int(pd.Timestamp.now().timestamp()*1000)
    start_time = int((pd.Timestamp.now()-pd.Timedelta(days=365)).timestamp()*1000)
    url = f"https://public.coindcx.com/market_data/candles?pair=B-STRK_USDT&interval=1m&startTime={start_time}&endTime={end_time}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()

    # Convert list of dicts to list of lists
    formatted_data = [
        [d["time"], d["open"], d["high"], d["low"], d["close"], d["volume"], 0]
        for d in data
    ]
    return formatted_data

def preprocess_data(data):
    """Process raw API data into structured DataFrame with new features"""
    columns = ['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume', 'OI']
    df = pd.DataFrame(data, columns=columns)
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)
    
    # Basic transformations
    df['log_close'] = np.log(df['Close'])
    df['close_diff'] = df['Close'].diff()
    
    # Momentum indicators
    df['rsi'] = talib.RSI(df['Close'], timeperiod=14)
    df['mom'] = talib.MOM(df['Close'], timeperiod=10)
    
    # EMA indicators
    df['ema_5'] = talib.EMA(df['Close'], timeperiod=5)
    df['ema_10'] = talib.EMA(df['Close'], timeperiod=10)
    df['ema_20'] = talib.EMA(df['Close'], timeperiod=20)
    df['ema_50'] = talib.EMA(df['Close'], timeperiod=50)
    
    # Price to EMA ratios
    df['close_ema_5_ratio'] = df['Close'] / df['ema_5']
    df['close_ema_10_ratio'] = df['Close'] / df['ema_10']
    df['close_ema_20_ratio'] = df['Close'] / df['ema_20']
    df['close_ema_50_ratio'] = df['Close'] / df['ema_50']
    
    # Rate of Change indicators
    df['roc_5'] = talib.ROC(df['Close'], timeperiod=5)
    df['roc_10'] = talib.ROC(df['Close'], timeperiod=10)
    df['roc_15'] = talib.ROC(df['Close'], timeperiod=15)
    
    # Volatility indicators (standard deviation of returns)
    df['returns'] = df['Close'].pct_change()
    df['volatility_10'] = df['returns'].rolling(10).std()
    df['volatility_20'] = df['returns'].rolling(20).std()
    
    # Target calculation (EMA in future periods)
    df['Next_Close'] = df['Close'].shift(-TARGET_LOOKAHEAD)
    df['ema'] = talib.EMA(df['Next_Close'], timeperiod=EMA_PERIOD)
    
    # Clean data
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    return df

def create_sequences(df):
    """Create input sequences and targets for LSTM with new features"""
    features = [
        'log_close', 'close_diff', 'rsi', 'mom',
        'ema_5', 'ema_10', 'ema_20', 'ema_50',
        'close_ema_5_ratio', 'close_ema_10_ratio',
        'close_ema_20_ratio', 'close_ema_50_ratio',
        'roc_5', 'roc_10', 'roc_15',
        'volatility_10', 'volatility_20'
    ]
    target = 'ema'
    
    scaler_x = RobustScaler()
    scaler_y = RobustScaler()
    
    # Scale features
    X_scaled = scaler_x.fit_transform(df[features])
    
    # Calculate target (difference between future EMA and current EMA)
    ema_shifted = df[target].shift(-TARGET_LOOKAHEAD)
    valid_indices = ~ema_shifted.isna()
    predicted_diff = (ema_shifted[valid_indices] - df[target][valid_indices]) / ALPHA
    
    # Align features with target
    X_scaled = X_scaled[valid_indices.values]
    df = df[valid_indices]
    
    # Scale target
    y_scaled = scaler_y.fit_transform(predicted_diff.values.reshape(-1, 1))
    
    # Create sequences
    X, y = [], []
    for i in range(LOOKBACK, len(df) - TARGET_LOOKAHEAD):
        X.append(X_scaled[i - LOOKBACK:i])
        y.append(y_scaled[i - LOOKBACK][0])
    
    return np.array(X), np.array(y).reshape(-1, 1), df.iloc[LOOKBACK:-TARGET_LOOKAHEAD], scaler_x, scaler_y

def build_model(input_shape):
    """Construct LSTM model architecture"""
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape, kernel_regularizer=l2(0.01)),
        BatchNormalization(),
        Dropout(0.8),
        LSTM(64, return_sequences=True, kernel_regularizer=l2(0.01)),
        BatchNormalization(),
        Dropout(0.8),
        LSTM(32, kernel_regularizer=l2(0.01)),
        BatchNormalization(),
        Dropout(0.8),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='huber', metrics=['mae'])
    return model

def calculate_metrics(actual, predicted, title):
    """Calculate and print evaluation metrics"""
    print(f"\n{title} Metrics:")
    print("MAE:", mean_absolute_error(actual, predicted))
    print("RMSE:", np.sqrt(mean_squared_error(actual, predicted)))
    print("R2:", r2_score(actual, predicted))
    
    direction_correct = np.sign(actual[1:] - actual[:-1]) == np.sign(predicted[1:] - predicted[:-1])
    print("Direction Accuracy:", np.mean(direction_correct))
    return mean_absolute_error(actual, predicted)

def plot_results(df, y_true_ema, y_pred_ema, y_true_price, y_pred_price, title):
    """Visualize both EMA and Price predictions vs actuals"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # EMA plot
    ax1.plot(df.index[-len(y_true_ema):], y_true_ema, label='Actual EMA Future')
    ax1.plot(df.index[-len(y_pred_ema):], y_pred_ema, label='Predicted EMA Future', alpha=0.7)
    ax1.set_title(f'{title} - EMA Comparison')
    ax1.legend()
    
    # Price plot
    ax2.plot(df.index[-len(y_true_price):], y_true_price, label='Actual Price')
    ax2.plot(df.index[-len(y_pred_price):], y_pred_price, label='Predicted Price', alpha=0.7)
    ax2.set_title(f'{title} - Price Comparison')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

def main():
    # Data pipeline
    try:
        raw_data = fetch_historical_data()
        df = preprocess_data(raw_data)
        X, y, df, scaler_x, scaler_y = create_sequences(df)
    except Exception as e:
        print(f"Error in data pipeline: {e}")
        return

    # Train-test split
    split_index = int(0.8 * len(X))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    # Model training
    model = build_model((X.shape[1], X.shape[2]))
    
    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.1, patience=5)
    ]
    
    try:
        history = model.fit(
            X_train, y_train,
            epochs=100,
            batch_size=8,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
    except Exception as e:
        print(f"Error during model training: {e}")
        return
    
    # Plot training history
    plt.figure(figsize=(12, 5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Training History')
    plt.legend()
    plt.show()
    
    # Predictions
    try:
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
    except Exception as e:
        print(f"Error during prediction: {e}")
        return
    
    # Inverse scaling
    y_train_pred_inv = scaler_y.inverse_transform(y_train_pred)
    y_test_pred_inv = scaler_y.inverse_transform(y_test_pred)
    
    # Get base EMA values with safe indexing
    train_indices = range(len(y_train_pred))
    test_indices = range(len(y_train_pred), min(len(y_train_pred) + len(y_test_pred), len(df)))
    
    # Adjust predictions if we had to truncate test indices
    if len(test_indices) < len(y_test_pred):
        y_test_pred_inv = y_test_pred_inv[:len(test_indices)]
    
    base_ema_train = df['ema'].iloc[train_indices].values
    base_ema_test = df['ema'].iloc[test_indices].values
    
    # Reconstruct future EMA
    y_train_recon_ema = base_ema_train + (ALPHA * y_train_pred_inv.flatten())
    y_test_recon_ema = base_ema_test + (ALPHA * y_test_pred_inv.flatten())
    
    # Reconstruct prices from EMA
    y_train_recon_price = y_train_recon_ema * (EMA_PERIOD + 1) / 2 - df['ema'].iloc[train_indices].values * (EMA_PERIOD - 1) / 2
    y_test_recon_price = y_test_recon_ema * (EMA_PERIOD + 1) / 2 - df['ema'].iloc[test_indices].values * (EMA_PERIOD - 1) / 2
    
    # Get true future values with boundary checks
    y_train_true_ema = []
    y_test_true_ema = []
    y_train_true_price = []
    y_test_true_price = []
    
    for i in train_indices:
        future_idx = i + TARGET_LOOKAHEAD
        if future_idx < len(df):
            y_train_true_ema.append(df['ema'].iloc[future_idx])
            y_train_true_price.append(df['Next_Close'].iloc[i])  # This is the actual future price
    
    for i in test_indices:
        future_idx = i + TARGET_LOOKAHEAD
        if future_idx < len(df):
            y_test_true_ema.append(df['ema'].iloc[future_idx])
            y_test_true_price.append(df['Next_Close'].iloc[i])  # This is the actual future price
    
    # Convert to numpy arrays
    y_train_true_ema = np.array(y_train_true_ema)
    y_test_true_ema = np.array(y_test_true_ema)
    y_train_true_price = np.array(y_train_true_price)
    y_test_true_price = np.array(y_test_true_price)
    
    # Trim predictions to match available true values
    y_train_recon_ema = y_train_recon_ema[:len(y_train_true_ema)]
    y_test_recon_ema = y_test_recon_ema[:len(y_test_true_ema)]
    y_train_recon_price = y_train_recon_price[:len(y_train_true_price)]
    y_test_recon_price = y_test_recon_price[:len(y_test_true_price)]
    
    # Only proceed if we have predictions to evaluate
    if len(y_train_true_ema) > 0 and len(y_train_recon_ema) > 0:
        calculate_metrics(y_train_true_ema, y_train_recon_ema, "Train EMA")
        calculate_metrics(y_train_true_price, y_train_recon_price, "Train Price")
    else:
        print("No training predictions to evaluate")
    
    if len(y_test_true_ema) > 0 and len(y_test_recon_ema) > 0:
        lstm_mae = calculate_metrics(y_test_true_ema, y_test_recon_ema, "Test EMA")
        calculate_metrics(y_test_true_price, y_test_recon_price, "Test Price")

        # Visualization
        plot_df = df.iloc[test_indices[0]:test_indices[-1]+1] if len(test_indices) > 0 else df.iloc[-len(y_test_recon_ema):]
        plot_results(plot_df, 
                   y_test_true_ema, y_test_recon_ema,
                   y_test_true_price, y_test_recon_price,
                   'Test Set Comparison')
        model.save('lstm_model_coindcx_optimized.h5')
        requests.post("http://localhost:5000/update", json={"Updated": "LSTM"})
        requests.post("http://localhost:5000/update", json={"LSTM": lstm_mae})
        
    else:
        print("No test predictions to evaluate")

if __name__ == "__main__":
    while True:
        main()
