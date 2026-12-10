import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from pyts.image import GramianAngularField
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from imblearn.over_sampling import RandomOverSampler
import talib
import joblib
from datetime import datetime, timedelta

# Parameters
WINDOW_SIZE = 5
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 0.001

CANDLE_PATTERNS = [
    'CDLDOJI', 'CDLHAMMER', 'CDLINVERTEDHAMMER', 'CDLENGULFING', 'CDLSHOOTINGSTAR',
    'CDLMORNINGSTAR', 'CDLEVENINGSTAR', 'CDLHANGINGMAN', 'CDLBELTHOLD', 'CDLPIERCING',
    'CDLHARAMI', 'CDL3WHITESOLDIERS', 'CDL3BLACKCROWS', 'CDLMARUBOZU', 'CDLSPINNINGTOP',
    'CDLDRAGONFLYDOJI', 'CDLGRAVESTONEDOJI', 'CDLTAKURI', 'CDL3INSIDE', 'CDL3OUTSIDE'
]

# --- Feature Engineering ---
def clean_data(df):
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(method='ffill', inplace=True)
    df.fillna(method='bfill', inplace=True)
    df.fillna(0, inplace=True)
    return df

def fetch_and_preprocess_data():
    end_time = int(datetime.now().timestamp() * 1000)
    start_time = int((datetime.now() - timedelta(days=365)).timestamp() * 1000)
    url = f"https://public.coindcx.com/market_data/candles?pair=B-STRK_USDT&interval=1m&startTime={start_time}&endTime={end_time}"
    response = requests.get(url)
    data = response.json()
    btc_data = pd.DataFrame(data)
    btc_data = btc_data.rename(columns={
        'open': 'Open',
        'high': 'High',
        'low': 'Low',
        'volume': 'Volume',
        'close': 'Close'
    })
    btc_data['time'] = pd.to_datetime(btc_data['time'], unit='ms')
    btc_data[['Open', 'High', 'Low', 'Close', 'Volume']] = btc_data[['Open', 'High', 'Low', 'Close', 'Volume']].astype(float)
    btc_data = clean_data(btc_data)

    # Basic transformations
    btc_data['log_close'] = np.log(btc_data['Close'])
    btc_data['close_diff'] = btc_data['Close'].diff()
    
    # Momentum indicators
    btc_data['rsi'] = talib.RSI(btc_data['Close'], timeperiod=14)
    btc_data['mom'] = talib.MOM(btc_data['Close'], timeperiod=10)
    
    # EMA indicators
    btc_data['ema_5'] = talib.EMA(btc_data['Close'], timeperiod=5)
    btc_data['ema_10'] = talib.EMA(btc_data['Close'], timeperiod=10)
    btc_data['ema_20'] = talib.EMA(btc_data['Close'], timeperiod=20)
    btc_data['ema_50'] = talib.EMA(btc_data['Close'], timeperiod=50)
    
    # Price to EMA ratios
    btc_data['close_ema_5_ratio'] = btc_data['Close'] / btc_data['ema_5']
    btc_data['close_ema_10_ratio'] = btc_data['Close'] / btc_data['ema_10']
    btc_data['close_ema_20_ratio'] = btc_data['Close'] / btc_data['ema_20']
    btc_data['close_ema_50_ratio'] = btc_data['Close'] / btc_data['ema_50']
    
    # Rate of Change indicators
    btc_data['roc_5'] = talib.ROC(btc_data['Close'], timeperiod=5)
    btc_data['roc_10'] = talib.ROC(btc_data['Close'], timeperiod=10)
    btc_data['roc_15'] = talib.ROC(btc_data['Close'], timeperiod=15)
    
    # Volatility indicators
    btc_data['returns'] = btc_data['Close'].pct_change()
    btc_data['volatility_10'] = btc_data['returns'].rolling(10).std()
    btc_data['volatility_20'] = btc_data['returns'].rolling(20).std()
    
    # Labeling: EMA 5/20 cross + RSI + momentum
    btc_data['ema5_above_20'] = (btc_data['ema_5'] > btc_data['ema_20']).astype(int)
    btc_data['ema5_cross_up'] = (btc_data['ema5_above_20'].diff() == 1).astype(int)
    btc_data['ema5_cross_down'] = (btc_data['ema5_above_20'].diff() == -1).astype(int)
    
    btc_data['label'] = 0
    btc_data['Next_Close'] = btc_data['Close'].shift(-1)
    btc_data.dropna(inplace=True)
    btc_data['close_diff'] = btc_data['Next_Close'] - btc_data['Close']
    upper_quantile = btc_data['close_diff'].quantile(0.90)
    lower_quantile = btc_data['close_diff'].quantile(0.10)
    # Buy signals (label 1) - Balanced conditions
    btc_data.loc[
        # EMA cross up with confirmation
        ((btc_data['ema5_cross_up'] == 1) & (btc_data['mom'] > 0)) | (btc_data['close_diff']>upper_quantile) |
        # Strong uptrend
        ((btc_data['ema5_above_20'] == 1) & (btc_data['mom'] > 0) & (btc_data['rsi'] < 65)) &
        # Oversold bounce
        ((btc_data['rsi'] < 30) & (btc_data['mom'] > 0) & (btc_data['Close'] > btc_data['ema_20'])),
        'label'
    ] = 1

    # btc_data.loc[
    #     (btc_data['ema5_cross_up'] == 1) |
    #     (btc_data['rsi'] < 30) |
    #     (btc_data['close_diff'] > upper_quantile),
    # 'label'
    # ] = 1

    # Sell signals (label 2) - Balanced conditions
    btc_data.loc[
        # EMA cross down with confirmation
        ((btc_data['ema5_cross_down'] == 1) & (btc_data['mom'] < 0)) | (btc_data['close_diff'] < lower_quantile) |
        # Strong downtrend
        ((btc_data['ema5_above_20'] == 0) & (btc_data['mom'] < 0) & (btc_data['rsi'] > 35)) &
        # Overbought reversal
        ((btc_data['rsi'] > 70) & (btc_data['mom'] < 0) & (btc_data['Close'] < btc_data['ema_20'])),
        'label'
    ] = 2

    btc_data.dropna(inplace=True)
    btc_data['label'] = btc_data['label'].astype(np.int64)
    
    features = [
        'log_close', 'close_diff', 'rsi', 'mom',
        'ema_5', 'ema_10', 'ema_20', 'ema_50',
        'close_ema_5_ratio', 'close_ema_10_ratio',
        'close_ema_20_ratio', 'close_ema_50_ratio',
        'roc_5', 'roc_10', 'roc_15',
        'volatility_10', 'volatility_20'
    ]
    
    scaler = MinMaxScaler(feature_range=(-1, 1))
    btc_data[features] = scaler.fit_transform(btc_data[features])
    joblib.dump(scaler, 'feature_scaler.pkl')
    return btc_data, features

def create_gaf_images(data, columns, window_size):
    gaf = GramianAngularField(method='summation', image_size=window_size)
    gaf_images = []
    for i in range(window_size, len(data)):
        window_data = data.iloc[i-window_size:i][columns].values.T.astype(np.float64)
        gaf_image = gaf.fit_transform(window_data)
        gaf_images.append(gaf_image)
    return np.array(gaf_images)

def create_cnn_model(input_shape):
    model = Sequential([
        Conv2D(32, (3, 3), activation='swish', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.2),
        Conv2D(64, (3, 3), activation='swish', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.2),
        Flatten(),
        Dense(128, activation='swish'),
        Dropout(0.3),
        Dense(3, activation='softmax')
    ])
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    print("Fetching and preprocessing data...")
    btc_data, features = fetch_and_preprocess_data()
    btc_data = btc_data.sample(frac=1).reset_index(drop=True)
    print("Creating GAF images...")
    gaf_images = create_gaf_images(btc_data, features, WINDOW_SIZE)
    X_gaf = np.transpose(gaf_images, (0, 2, 3, 1))
    y_labels = btc_data['label'].values[WINDOW_SIZE:]
    print("Class Distribution (Before):", np.bincount(y_labels))
    ros = RandomOverSampler(random_state=42)
    X_reshaped = X_gaf.reshape(X_gaf.shape[0], -1)
    X_resampled, y_resampled = ros.fit_resample(X_reshaped, y_labels)
    X_resampled = X_resampled.reshape(-1, WINDOW_SIZE, WINDOW_SIZE, len(features))
    print("Class Distribution (After):", np.bincount(y_resampled))
    X_train, X_val, y_train, y_val = train_test_split(
        X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled)
    print("Creating CNN model...")
    model = create_cnn_model((WINDOW_SIZE, WINDOW_SIZE, len(features)))
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=0.00001, verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    print("Training model...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=[reduce_lr, early_stop],
        verbose=1
    )
    print("Evaluating model...")
    y_pred = model.predict(X_val)
    y_pred_classes = np.argmax(y_pred, axis=1)
    print("Classification Report:")
    print(classification_report(y_val, y_pred_classes, target_names=['Hold', 'Buy', 'Sell']))
    model.save('cnn_model_coindcx_optimized.h5')
    print("Model saved as 'cnn_model_coindcx_optimized.h5'")
    requests.post("http://localhost:5000/update", json={"Updated": "CNN"})

if __name__ == "__main__":
    while True:
        main()
