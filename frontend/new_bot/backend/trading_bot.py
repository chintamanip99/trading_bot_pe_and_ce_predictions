import os
import sys
import json
import hmac
import time
import uuid
import queue
import hashlib
import logging
import threading
import warnings
import datetime
from datetime import timedelta

import numpy as np
import pandas as pd
import requests
import socketio
import talib
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.nn import softmax
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from pyts.image import GramianAngularField
from flask import Flask, request, jsonify
from flask_cors import CORS, cross_origin

warnings.filterwarnings("ignore")

app = Flask(__name__)
cors = CORS(app)
app.config['CORS_HEADERS'] = 'Content-Type'

# =============================================================================
# Configuration
# =============================================================================
# Keys are read from environment variables (never hardcode them in source).
#   export COINDCX_KEY="..."
#   export COINDCX_SECRET="..."
API_KEY = "25cfd2c369224d983d263096beb1748faf683f54d1468435"
API_SECRET = "a0501522facc1a37495020de16053ddcbb5906c88204fdda8eb0b140e09529ab"


# ---- TRADING MODE ----
# PAPER_TRADE=True  -> simulated fills, simulated balance, no real orders (DEFAULT)
# PAPER_TRADE=False -> requires LIVE_TRADING=true to send real orders
PAPER_TRADE = os.environ.get("PAPER_TRADE", "true").lower() == "true"
LIVE_TRADING = (not PAPER_TRADE) and os.environ.get("LIVE_TRADING", "false").lower() == "true"

# ---- CAPITAL (NO LEVERAGE, USE ALL 1000 USDT) ----
INITIAL_BALANCE = float(os.environ.get("INITIAL_BALANCE", "1000.0"))  # USDT (paper starting cash)
MAX_CAPITAL = float(os.environ.get("MAX_CAPITAL", "1000.0"))          # hard cap: never deploy more than this (USDT)
EXCHANGE_LEVERAGE = 1            # only sent to the exchange API (field is required); 1 = no leverage
POSITION_SIZE_PCT = 1.0          # use 100% of usable capital in each trade
MIN_POSITION_SIZE = 0.0          # no artificial floor
FIXED_SHARES = None              # None -> size dynamically from capital

# Paper mode: full 1000 USDT goes into the position, fees are deducted from PnL at exit.
# Live mode: the exchange charges fees from the wallet, so the entry fee is reserved.
RESERVE_ENTRY_FEE = not PAPER_TRADE

PAIR = "B-STRK_USDT"
LOOKBACK = 60
WINDOW_SIZE = 60
HISTORY_KEEP = LOOKBACK * 2

max_positions = 1
min_price_distance = 0.1
trade_cooldown = timedelta(minutes=1)

MAKER_FEE = 0.0002
TAKER_FEE = 0.0005

TARGET_PCT = 0.012
STOP_LOSS_PCT = 0.012
MAX_HOLD_MINUTES = 120

# ---- SAFETY ----
MAX_TICK_JUMP = 0.05             # reject ticks more than 5% away from the last accepted price
MAX_BAD_TICK_STREAK = 5          # this many CONSISTENT rejected ticks (same source) in a row -> accept (real gap)
MAX_BAD_TICK_SECONDS = 30        # ...or >=3 consistent rejected ticks spanning this many seconds -> accept
PAPER_MAX_STOP_SLIPPAGE = 0.005  # paper mode: stop fills at most 0.5% beyond the stop level

# ---- TICK PIPELINE ----
TRADE_FRESH_SECONDS = 10         # candlestick prices are ignored while trade ticks are this fresh
TICK_QUEUE_MAX = 5000

BALANCE_TTL = 30

API_BASE = "https://api.coindcx.com"
SOCKET_ENDPOINT = "wss://stream.coindcx.com"

FEATURES = [
    'log_close', 'close_diff', 'rsi', 'mom',
    'ema_5', 'ema_10', 'ema_20', 'ema_50',
    'close_ema_5_ratio', 'close_ema_10_ratio',
    'close_ema_20_ratio', 'close_ema_50_ratio',
    'roc_5', 'roc_10', 'roc_15',
    'volatility_10', 'volatility_20'
]

# =============================================================================
# Global state
# =============================================================================
active_positions = []
position_lock = threading.RLock()
order_lock = threading.Lock()
balance_lock = threading.Lock()

trade_log_global = []
closed_trades = []

total_fees = 0.0
total_pnl = 0.0
current_pengu_price = None
cnn_model = None
lstm_model = None
lstm_mae = 0.0
models_loaded = False
lstm_scaler = RobustScaler()
cnn_scaler = MinMaxScaler(feature_range=(-1, 1))
target_scaler = RobustScaler()
full_data = []
current_candle = None
current_status = ""
last_price = None
last_price_time = 0.0
last_status_length = 0
needed = 0.0
order_status = "unknown"
last_trade_time = None

# ---- PAPER / LIVE ACCOUNT LEDGER ----
paper_cash = min(INITIAL_BALANCE, MAX_CAPITAL)   # cash not tied up in open positions (paper mode)
_balance_cache = None
_balance_time = 0.0

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("trading_bot.log"),
        logging.StreamHandler()
    ]
)


# =============================================================================
# Account / balance helpers
# =============================================================================
def paper_equity():
    """Total paper equity = free cash + capital in open positions + unrealized PnL."""
    with position_lock:
        used_capital = sum(p.margin_used for p in active_positions if not p.exited)
        unrealized = 0.0
        for p in active_positions:
            if p.exited:
                continue
            px = float(last_price) if last_price else p.entry_price
            if p.position_type == "long":
                unrealized += (px - p.entry_price) * p.shares
            else:
                unrealized += (p.entry_price - px) * p.shares
        return paper_cash + used_capital + unrealized


def paper_free_margin():
    """Free cash = cash not tied up in open positions."""
    return paper_cash


def usable_capital():
    """Capital the bot may deploy right now: free cash, capped at MAX_CAPITAL."""
    if PAPER_TRADE:
        avail = paper_free_margin()
    else:
        avail = get_balance()
    return max(0.0, min(avail, MAX_CAPITAL))


def get_balance(force=False):
    """Unified account balance getter.
    - Paper mode: returns live paper equity (free cash + open position cost + unrealized PnL)
    - Live mode: cached exchange wallet balance
    """
    global _balance_cache, _balance_time

    if PAPER_TRADE:
        return paper_equity()

    with balance_lock:
        now = time.time()
        if not force and _balance_cache is not None and (now - _balance_time) < BALANCE_TTL:
            return _balance_cache
        try:
            _balance_cache = fetch_balance()
        except Exception as e:
            logging.error(f"Balance fetch error: {e}")
            if _balance_cache is None:
                _balance_cache = 0.0
        _balance_time = now
        return _balance_cache


def fetch_balance():
    """Real CoinDCX futures USDT wallet balance."""
    response = signed_request("GET", "/exchange/v1/derivatives/futures/wallets",
                              {"timestamp": int(round(time.time() * 1000))})
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(f"Non-JSON response ({response.status_code}): {response.text}")

    if response.status_code != 200 or not isinstance(data, list):
        raise RuntimeError(f"Balance fetch failed ({response.status_code}): {data}")

    return float(next(
        (item['balance'] for item in data if item.get('currency_short_name') == 'USDT'),
        0.0
    ))


def signed_request(method, path, body):
    if not API_KEY or not API_SECRET:
        raise RuntimeError("COINDCX_KEY / COINDCX_SECRET environment variables are not set")
    json_body = json.dumps(body, separators=(',', ':'))
    signature = hmac.new(API_SECRET.encode('utf-8'), json_body.encode(), hashlib.sha256).hexdigest()
    headers = {
        'Content-Type': 'application/json',
        'X-AUTH-APIKEY': API_KEY,
        'X-AUTH-SIGNATURE': signature
    }
    return requests.request(method, API_BASE + path, data=json_body, headers=headers, timeout=10)


def place_order(side, price, shares, position_id=None):
    """Paper mode: simulate fill (ledger is handled in execute_trade / check_positions).
    Live mode: send real market order.
    """
    if PAPER_TRADE:
        notional = price * shares
        fee = notional * TAKER_FEE
        logging.info(f"[PAPER] {side} {shares} on {PAIR} at ~{price} | notional={notional:.4f} fee={fee:.4f}")
        return {"paper": True, "fill_price": price, "shares": shares}

    with order_lock:
        body = {
            "timestamp": int(round(time.time() * 1000)),
            "order": {
                "side": side,
                "pair": PAIR,
                "order_type": "market_order",
                "total_quantity": shares,
                "leverage": EXCHANGE_LEVERAGE,
                "notification": "email_notification",
                "time_in_force": "good_till_cancel",
                "hidden": False,
                "post_only": False
            }
        }
        logging.info(f"Placing {side} order: {shares} on {PAIR} at ~{price}")

        try:
            response = signed_request("POST", "/exchange/v1/derivatives/futures/orders/create", body)
        except Exception as e:
            logging.error(f"Order request error: {e}")
            return None

        if response.status_code != 200:
            logging.error(f"Order failed ({response.status_code}): {response.text}")
            return None

        try:
            order_response = response.json()
        except ValueError:
            logging.error(f"Order response not JSON: {response.text}")
            return None

        logging.info(f"Order response: {order_response}")

        order_id = None
        if isinstance(order_response, dict):
            if order_response.get('orders'):
                order_id = order_response['orders'][0].get('id')
            else:
                order_id = order_response.get('id')

        if position_id and order_id:
            with position_lock:
                for position in active_positions:
                    if position.id == position_id:
                        position.order_id = order_id
                        logging.info(f"Linked order {order_id} to position {position_id}")

        return order_response


def order_and_balance_update():
    global order_status
    if not API_KEY or not API_SECRET:
        logging.error("Order channel not started: API keys are missing")
        return

    channel_name = "coindcx"
    body = {"channel": channel_name}
    json_body = json.dumps(body, separators=(',', ':'))
    signature = hmac.new(API_SECRET.encode('utf-8'), json_body.encode(), hashlib.sha256).hexdigest()

    sio2 = socketio.Client()

    @sio2.event
    def connect():
        logging.info("Connected to order channel!")
        sio2.emit('join', {'channelName': channel_name, 'authSignature': signature, 'apiKey': API_KEY})

    @sio2.on('order-update')
    def on_order_update(response):
        global order_status
        if isinstance(response, dict) and 'data' in response:
            try:
                order_data = json.loads(response['data'])
                if isinstance(order_data, list) and len(order_data) > 0:
                    status = order_data[0].get('status', 'unknown')
                    logging.info(f"Order status: {status}")
                    order_status = status
                    if status == "filled":
                        order_id = order_data[0].get('id') or order_data[0].get('order_id')
                        with position_lock:
                            for position in active_positions:
                                if position.order_id and position.order_id == order_id:
                                    position.order_filled = True
                                    logging.info(f"Order {order_id} filled for position {position.id}")
            except json.JSONDecodeError:
                logging.error("Failed to parse order data")

    try:
        sio2.connect(SOCKET_ENDPOINT, transports=['websocket'])
        sio2.wait()
    except Exception as e:
        logging.error(f"Order websocket failed: {e}")


# =============================================================================
# Positions
# =============================================================================
class TradePosition:
    def __init__(self, position_type, entry_price, shares, predicted_move):
        self.id = str(uuid.uuid4())
        self.position_type = position_type.lower()
        self.entry_price = float(entry_price)
        self.shares = float(shares)
        self.entry_time = datetime.datetime.now()
        self.exited = False
        self.position_value = self.entry_price * self.shares
        self.margin_used = self.position_value          # no leverage: full notional is the capital tied up
        self.entry_fee = self.position_value * TAKER_FEE
        self.exit_fee = 0.0
        self.pnl = 0.0
        self.order_filled = PAPER_TRADE
        self.order_id = None
        self.set_stop_target()

    def set_stop_target(self):
        if self.position_type == "long":
            self.target = round(self.entry_price * (1 + TARGET_PCT), 8)
            self.stop_loss = round(self.entry_price * (1 - STOP_LOSS_PCT), 8)
        else:
            self.target = round(self.entry_price * (1 - TARGET_PCT), 8)
            self.stop_loss = round(self.entry_price * (1 + STOP_LOSS_PCT), 8)


def check_positions(current_price):
    """Check TP / SL / time limit. Paper-ledger settlement happens in the SAME lock
    that marks the position exited, so the balance is never read in a half-updated state."""
    global active_positions, total_fees, total_pnl, last_trade_time, paper_cash

    current_price = float(current_price)
    done = []

    with position_lock:
        for position in active_positions:
            if position.exited:
                continue

            reason = None
            if position.position_type == "long":
                if current_price >= position.target:
                    reason = "target"
                elif current_price <= position.stop_loss:
                    reason = "stop loss"
            else:
                if current_price <= position.target:
                    reason = "target"
                elif current_price >= position.stop_loss:
                    reason = "stop loss"

            if not reason and (datetime.datetime.now() - position.entry_time) > timedelta(minutes=MAX_HOLD_MINUTES):
                reason = "time limit"

            if not reason:
                continue

            # ---- decide the fill price ----
            exit_price = current_price
            if PAPER_TRADE and reason == "target":
                exit_price = position.target                      # fill at the target level, no overshoot
            elif PAPER_TRADE and reason == "stop loss":
                # real stops slip, but cap the paper slippage so one odd tick can't wreck the account
                if position.position_type == "long":
                    exit_price = max(current_price, position.stop_loss * (1 - PAPER_MAX_STOP_SLIPPAGE))
                else:
                    exit_price = min(current_price, position.stop_loss * (1 + PAPER_MAX_STOP_SLIPPAGE))

            if position.position_type == "long":
                gross = (exit_price - position.entry_price) * position.shares
            else:
                gross = (position.entry_price - exit_price) * position.shares

            position.exit_fee = exit_price * position.shares * TAKER_FEE
            net_pnl = gross - position.entry_fee - position.exit_fee
            position.pnl = net_pnl

            total_fees += position.entry_fee + position.exit_fee
            total_pnl += net_pnl
            last_trade_time = datetime.datetime.now()

            # Paper ledger: release the capital + net PnL (fees are inside net_pnl),
            # done in the same lock as exited=True
            if PAPER_TRADE:
                paper_cash += position.margin_used + net_pnl

            position.exited = True
            done.append((position, exit_price, reason, net_pnl))

        if done:
            active_positions = [p for p in active_positions if not p.exited]

    # orders / logging outside the lock
    for position, exit_price, reason, net_pnl in done:
        side = "sell" if position.position_type == "long" else "buy"
        place_order(side, exit_price, position.shares, position.id)

        balance = get_balance(force=LIVE_TRADING)

        trade_log = (
            f"✅ EXIT {position.position_type.upper()} ({reason}): "
            f"Entry: {position.entry_price:.8f} | Trigger price: {current_price:.8f} | "
            f"Exit: {exit_price:.8f} | PnL: {net_pnl:.4f} USDT | "
            f"Fees: {position.entry_fee + position.exit_fee:.4f} USDT | "
            f"Balance: {balance:.2f} USDT"
        )
        trade_log_global.append(trade_log)
        closed_trades.append({
            'type': position.position_type,
            'entry_price': position.entry_price,
            'exit_price': exit_price,
            'trigger_price': current_price,
            'reason': reason,
            'pnl': net_pnl,
            'fees': position.entry_fee + position.exit_fee,
            'balance': balance,
            'status': 'closed'
        })
        logging.info(f"\n{'=' * 60}\n{trade_log}\n{'=' * 60}")


def calculate_position_size(price):
    """Use ALL usable capital (max MAX_CAPITAL = 1000 USDT) as the position notional.

    Paper mode: notional = usable capital exactly (fees are deducted from PnL at exit).
    Live mode : the entry fee is reserved so the exchange doesn't reject the order:
                notional = usable / (1 + TAKER_FEE)

    Returns number of base-asset units (shares).
    """
    usable = usable_capital() * POSITION_SIZE_PCT
    if usable <= 0 or price <= 0:
        return 0.0

    if RESERVE_ENTRY_FEE:
        notional = usable / (1.0 + TAKER_FEE)
    else:
        notional = usable

    shares = notional / price
    return max(MIN_POSITION_SIZE, shares)


def can_open_new_position():
    with position_lock:
        if len(active_positions) >= max_positions:
            return False
    return usable_capital() > 1.0


def is_valid_new_position(position_type, entry_price):
    with position_lock:
        for position in active_positions:
            if (position.position_type == position_type and
                    abs(entry_price - position.entry_price) < min_price_distance):
                return False
        return True


def execute_trade(signal, price, predicted_price):
    global last_trade_time, paper_cash

    if last_trade_time and (datetime.datetime.now() - last_trade_time) < trade_cooldown:
        logging.info("Trade cooldown active - skipping new trade")
        return

    if signal not in (1, 2):
        return

    if not can_open_new_position():
        return

    position_type = "long" if signal == 1 else "short"
    if not is_valid_new_position(position_type, price):
        logging.info("Invalid position - too close to existing position")
        return

    shares = FIXED_SHARES if FIXED_SHARES else calculate_position_size(price)
    if shares <= 0:
        logging.warning("Position size computed as 0 - skipping")
        return

    notional = price * shares
    required_funds = notional + (notional * TAKER_FEE if RESERVE_ENTRY_FEE else 0.0)

    # Hard cap + funds check (tiny tolerance for float rounding)
    available = usable_capital()
    tol = 1e-6
    if required_funds > available + tol or required_funds > MAX_CAPITAL + tol:
        logging.warning(
            f"Insufficient funds / cap exceeded: usable={available:.4f} | "
            f"required={required_funds:.4f} | cap={MAX_CAPITAL:.4f}"
        )
        return

    new_position = TradePosition(position_type, price, shares, predicted_price - price)

    with position_lock:
        active_positions.append(new_position)
        last_trade_time = datetime.datetime.now()
        # Reserve capital from paper cash
        if PAPER_TRADE:
            paper_cash -= new_position.margin_used

    side = "buy" if signal == 1 else "sell"
    result = place_order(side, price, shares, new_position.id)

    if result is None:
        with position_lock:
            if new_position in active_positions:
                active_positions.remove(new_position)
            if PAPER_TRADE:
                paper_cash += new_position.margin_used  # refund
        logging.error("Entry order failed - position discarded")
        return

    trade_log = (
        f"{'🚀📈 LONG' if signal == 1 else '📉🔻 SHORT'} opened at {price:.8f} | "
        f"Size: {shares:.2f} | Invested: {notional:.4f} USDT | "
        f"Target: {new_position.target:.8f} | SL: {new_position.stop_loss:.8f} | "
        f"Equity: {get_balance():.2f} USDT"
    )
    trade_log_global.append(trade_log)
    logging.info(f"\n{trade_log}")


# =============================================================================
# Models / features
# =============================================================================
def swish(x):
    return tf.nn.swish(x)


tf.keras.utils.get_custom_objects().update({'swish': swish})


def update_status_display(status):
    global last_status_length
    sys.stdout.write('\r' + ' ' * last_status_length)
    sys.stdout.write('\r' + status)
    sys.stdout.flush()
    last_status_length = len(status)


def clean_data(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.ffill().bfill().fillna(0)
    return df


def add_features(df):
    df = df.copy()
    close = df['Close'].astype(float).values

    df['log_close'] = np.log(close)
    df['close_diff'] = df['Close'].astype(float).diff()
    df['rsi'] = talib.RSI(close, timeperiod=14)
    df['mom'] = talib.MOM(close, timeperiod=10)

    for p in (5, 10, 20, 50):
        df[f'ema_{p}'] = talib.EMA(close, timeperiod=p)
        df[f'close_ema_{p}_ratio'] = close / df[f'ema_{p}']

    for p in (5, 10, 15):
        df[f'roc_{p}'] = talib.ROC(close, timeperiod=p)

    df['returns'] = df['Close'].astype(float).pct_change()
    df['volatility_10'] = df['returns'].rolling(10, min_periods=1).std()
    df['volatility_20'] = df['returns'].rolling(20, min_periods=1).std()

    return clean_data(df)


def initialize_scalers(df):
    df = add_features(df)
    lstm_scaler.fit(df[FEATURES].values)
    cnn_scaler.fit(df[FEATURES].values)
    target_scaler.fit(df['Close'].values.reshape(-1, 1))


def load_models(model=None):
    global lstm_model, cnn_model, models_loaded
    custom_objects = {'swish': swish}
    try:
        if model == 'LSTM':
            lstm_model = load_model("lstm_model_coindcx_optimized.h5", compile=False, custom_objects=custom_objects)
            logging.info("LSTM model loaded successfully")
        elif model == 'CNN':
            cnn_model = load_model("cnn_model_coindcx_optimized.h5", compile=False, custom_objects=custom_objects)
            logging.info("CNN model loaded successfully")

        if lstm_model is not None and cnn_model is not None:
            models_loaded = True
        return True
    except Exception as e:
        logging.error(f"Error loading {model} model: {str(e)}")
        return False


def fetch_initial_data():
    end_time = int(datetime.datetime.now().timestamp() * 1000)
    start_time = int((datetime.datetime.now() - timedelta(days=365)).timestamp() * 1000)
    url = (f"https://public.coindcx.com/market_data/candles?pair={PAIR}"
           f"&interval=1m&startTime={start_time}&endTime={end_time}")
    try:
        response = requests.get(url, timeout=60)
        data = response.json()
        df = pd.DataFrame(data).rename(columns={
            'open': 'Open', 'high': 'High', 'low': 'Low',
            'volume': 'Volume', 'close': 'Close'
        })
        df['time'] = pd.to_datetime(df['time'], unit='ms')
        df = df.sort_values('time').reset_index(drop=True)
        cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        df[cols] = df[cols].astype(float)
        return df
    except Exception as e:
        logging.error(f"Error fetching initial data: {e}")
        return None


# =============================================================================
# Prediction
# =============================================================================
def predict(df):
    global current_status, last_price, lstm_mae, needed

    if lstm_model is None or cnn_model is None:
        return

    try:
        df = add_features(df)
        current_price = float(df['Close'].iloc[-1])

        # NOTE: TP/SL exits are checked on every accepted tick in handle_tick(),
        # so they no longer depend on this (slow) function.

        _, lstm_steps, lstm_feats = lstm_model.input_shape
        if lstm_feats != len(FEATURES):
            raise ValueError(
                f"LSTM expects {lstm_feats} features but FEATURES has {len(FEATURES)}. "
                "Use the exact feature list from training."
            )
        lstm_X = df[FEATURES].values[-lstm_steps:]
        scaled_data = lstm_scaler.transform(lstm_X)
        lstm_input = scaled_data.reshape((1, lstm_steps, len(FEATURES)))
        predicted_price_scaled = lstm_model.predict(lstm_input, verbose=0)
        predicted_price = float(target_scaler.inverse_transform(predicted_price_scaled)[0][0])

        _, img_h, img_w, img_c = cnn_model.input_shape
        if img_h != img_w:
            raise ValueError(f"CNN expects non-square input {img_h}x{img_w}; GAF images are square")
        if img_c != len(FEATURES):
            raise ValueError(
                f"CNN expects {img_c} channels but FEATURES has {len(FEATURES)}. "
                "Use the exact feature list from training."
            )
        if len(df) < img_h:
            return

        cnn_data = df[FEATURES].tail(img_h).values
        scaled_cnn = cnn_scaler.transform(cnn_data)
        gaf = GramianAngularField(method="summation", image_size=img_h)
        gaf_image = gaf.fit_transform(scaled_cnn.T)
        gaf_image = np.transpose(gaf_image, (1, 2, 0))
        cnn_X = np.expand_dims(gaf_image, axis=0)

        cnn_pred = cnn_model.predict(cnn_X, verbose=0)
        cnn_signal = int(np.argmax(cnn_pred, axis=1)[0])
        cnn_confidence = float(softmax(cnn_pred).numpy()[0][cnn_signal])

        signal = 0
        price_diff = predicted_price - current_price
        needed = current_price * 0.01 + lstm_mae

        if cnn_signal == 1 and price_diff > needed:
            signal = 1
        elif cnn_signal == 2 and price_diff < -needed:
            signal = 2

        if signal in (1, 2):
            # Use the freshest price (prediction takes a while, price may have moved)
            fresh_price = float(last_price) if last_price else current_price
            execute_trade(signal, fresh_price, predicted_price)

        mode_str = 'PAPER' if PAPER_TRADE else ('LIVE' if LIVE_TRADING else 'DRY RUN')
        current_status = (
            f"Price: {current_price:.8f} | Pred: {predicted_price:.8f} | "
            f"Diff: {price_diff:.8f} | Signal: {signal} | "
            f"LSTM MAE: {lstm_mae:.8f} | Needed: {needed:.8f} | "
            f"CNN: {cnn_signal} (Conf: {cnn_confidence:.2%}) | "
            f"Equity: {get_balance():.4f} USDT | Positions: {len(active_positions)}/{max_positions} | "
            f"Total PnL: {total_pnl:.4f} USDT | Fees: {total_fees:.2f} USDT | "
            f"Mode: {mode_str}"
        )
        update_status_display(current_status)

    except Exception as e:
        import traceback
        error_msg = f"Predict error: {str(e)}\n{traceback.format_exc()}"
        current_status = error_msg
        update_status_display(current_status)
        logging.error(error_msg)


# =============================================================================
# Market data websocket
# =============================================================================
# NOTE: CoinDCX's Socket.IO server only supports the Socket.IO v2 protocol.
# Use:  pip install "python-socketio[client]==4.6.1" "python-engineio==3.14.2" websocket-client
# Newer python-socketio (5.x) can connect-look-fine but never receive events.
#
# PIPELINE (fixes the "price gets stuck" problem):
#   socket handlers  -> only parse + enqueue (fast, never block)
#   tick_worker      -> ONE thread that applies ticks strictly in order
#   predict_worker   -> ONE thread that runs the slow TF inference
#
# Previously python-socketio ran every message in its own thread, so ticks were
# processed out of order (an old price could overwrite a newer one), and the slow
# prediction ran inside the handler threads.
DEBUG_WS = os.environ.get("DEBUG_WS", "false").lower() == "true"   # DEBUG_WS=true -> log every raw message
CANDLE_CHANNEL = f"{PAIR}_1m-futures"        # event: 'candlestick'
TRADES_CHANNEL = f"{PAIR}@trades-futures"    # event: 'new-trade'  (real-time last-trade price)
STALE_AFTER = 15         # seconds without a websocket message -> use REST price as a fallback
RECONNECT_AFTER = 90     # seconds without a websocket message -> force a websocket reconnect

tick_lock = threading.Lock()
tick_queue = queue.Queue(maxsize=TICK_QUEUE_MAX)
predict_event = threading.Event()

ws_client = None
last_ws_tick_time = 0.0       # last time ANY ws message (trade or candle) was received
last_trade_tick_time = 0.0    # last time a ws trade message was received
_last_trade_ts = 0.0          # exchange timestamp of the newest trade applied (ordering guard)
_reject_state = {}            # per-source state for the big-jump filter
_ws_started_at = time.time()
_ws_msg_counts = {}
_ws_warn_counts = {}


def _log_raw(event, response):
    """Log the first few raw messages per event (always), or every message if DEBUG_WS."""
    n = _ws_msg_counts.get(event, 0) + 1
    _ws_msg_counts[event] = n
    if DEBUG_WS or n <= 3:
        logging.info(f"[WS RAW] {event} #{n}: {str(response)[:500]}")


def _warn_limited(key, msg, limit=5):
    n = _ws_warn_counts.get(key, 0) + 1
    _ws_warn_counts[key] = n
    if n <= limit:
        logging.warning(msg)


def _extract_dict(payload, prefer_last=False):
    """CoinDCX payloads come in several shapes: dict, JSON string,
    {'data': '<json string>'}, {'data': [ {...} ]}, plain lists. Unwrap to one flat dict."""
    price_keys = ('close', 'Close', 'c', 'p', 'price')
    for _ in range(5):
        if isinstance(payload, (str, bytes)):
            try:
                payload = json.loads(payload)
            except ValueError:
                return None
        elif isinstance(payload, list):
            if not payload:
                return None
            payload = payload[-1] if prefer_last else payload[0]
        elif isinstance(payload, dict):
            if 'data' in payload and not any(k in payload for k in price_keys):
                payload = payload['data']
            else:
                break
        else:
            return None
    return payload if isinstance(payload, dict) else None


def _get_price(d):
    for key in ('close', 'Close', 'c', 'p', 'price', 'last_price'):
        if key in d:
            try:
                v = float(d[key])
                if v > 0:
                    return v
            except (TypeError, ValueError):
                pass
    return None


def _get_volume(d):
    for key in ('volume', 'Volume', 'v'):
        if key in d:
            try:
                return float(d[key])
            except (TypeError, ValueError):
                pass
    return None


def _get_trade_ts(d):
    """Exchange timestamp of a trade message (used only to drop out-of-order trades)."""
    for key in ('T', 't', 'timestamp', 'time'):
        if key in d:
            try:
                return float(d[key])
            except (TypeError, ValueError):
                pass
    return None


def enqueue_tick(price, volume, source, ts=None):
    """Called from socket threads. Must be fast and must never block."""
    global last_ws_tick_time, last_trade_tick_time

    now = time.time()
    # Mark liveness on RECEIPT (before any filtering), so the watchdog measures
    # connection health and not "was the price accepted".
    if source in ("trade", "candle"):
        last_ws_tick_time = now
    if source == "trade":
        last_trade_tick_time = now

    item = (price, volume, source, ts)
    try:
        tick_queue.put_nowait(item)
    except queue.Full:
        # drop the oldest tick, keep the newest
        try:
            tick_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            tick_queue.put_nowait(item)
        except queue.Full:
            pass


def _accept_price(new_price, source):
    """Big-jump sanity filter.

    A tick more than MAX_TICK_JUMP away from the last accepted price is held back.
    If the SAME source keeps sending consistent prices at the new level
    (MAX_BAD_TICK_STREAK ticks, or >=3 ticks over MAX_BAD_TICK_SECONDS), it is a real
    move and the new level is accepted.

    State is kept per source so that a stale tick from one stream can no longer
    keep resetting the counter and freeze the price forever.
    """
    global last_price

    if not last_price:
        return True

    jump = abs(new_price / last_price - 1)
    if jump <= MAX_TICK_JUMP:
        _reject_state.pop(source, None)
        return True

    now = time.time()
    st = _reject_state.get(source)
    if st and abs(new_price / st['anchor'] - 1) <= MAX_TICK_JUMP:
        st['count'] += 1
        st['anchor'] = new_price
    else:
        st = {'anchor': new_price, 'count': 1, 'since': now}
        _reject_state[source] = st

    _warn_limited(
        'bad_tick',
        f"Rejected {source} tick {new_price} (last accepted {last_price}, jump {jump:.2%}, "
        f"consistent streak {st['count']})",
        limit=30
    )

    if st['count'] >= MAX_BAD_TICK_STREAK or (st['count'] >= 3 and now - st['since'] >= MAX_BAD_TICK_SECONDS):
        logging.warning(
            f"{st['count']} consistent {source} ticks at the new level - accepting {new_price} as a real move"
        )
        _reject_state.clear()
        return True

    return False


def handle_tick(new_price, volume=None, source="trade", ts=None):
    """Applies ONE price update. Only ever called from the single tick_worker thread,
    so ticks are processed strictly in arrival order.
    Updates the live price, builds the 1m candle, checks TP/SL, and wakes the predictor."""
    global full_data, last_price, last_price_time, current_pengu_price, current_candle, _last_trade_ts

    # ---- drop out-of-order trades ----
    if source == "trade" and ts is not None:
        if ts < _last_trade_ts:
            return
        _last_trade_ts = ts

    # ---- candlestick prices are only a fallback: while trades are flowing, they can be stale ----
    if source == "candle" and (time.time() - last_trade_tick_time) < TRADE_FRESH_SECONDS:
        if volume is not None:
            with tick_lock:
                if current_candle is not None:
                    current_candle['Volume'] = volume
        return

    # ---- sanity filter ----
    if not _accept_price(new_price, source):
        return

    with tick_lock:
        now = datetime.datetime.now()
        minute_key = now.replace(second=0, microsecond=0)

        last_price = new_price
        last_price_time = time.time()
        current_pengu_price = new_price

        if current_candle is None:
            current_candle = {'Open': new_price, 'High': new_price, 'Low': new_price,
                              'Close': new_price,
                              'Volume': volume if volume is not None else 0.0,
                              'Timestamp': minute_key}
        elif minute_key != current_candle['Timestamp']:
            full_data.append({k: v for k, v in current_candle.items() if k != 'Timestamp'})
            full_data = full_data[-HISTORY_KEEP:]
            current_candle = {'Open': new_price, 'High': new_price, 'Low': new_price,
                              'Close': new_price,
                              'Volume': volume if volume is not None else 0.0,
                              'Timestamp': minute_key}
        else:
            current_candle['High'] = max(current_candle['High'], new_price)
            current_candle['Low'] = min(current_candle['Low'], new_price)
            current_candle['Close'] = new_price
            if volume is not None:
                current_candle['Volume'] = volume

        ready = len(full_data) >= LOOKBACK

    # Check TP / SL / time-limit on EVERY accepted tick, independent of the slow model prediction.
    if active_positions:
        try:
            check_positions(new_price)
        except Exception as e:
            logging.error(f"check_positions error: {e}")

    if ready:
        predict_event.set()


def tick_worker():
    """Single consumer: applies queued ticks one by one, in order."""
    while True:
        price, volume, source, ts = tick_queue.get()
        try:
            handle_tick(price, volume, source, ts)
        except Exception as e:
            logging.error(f"tick_worker error: {e}")


def predict_worker():
    """Runs the slow model inference in its own thread so ticks are never blocked by it.
    If many ticks arrive while a prediction runs, they collapse into ONE next prediction."""
    while True:
        predict_event.wait()
        predict_event.clear()

        with tick_lock:
            if len(full_data) >= LOOKBACK and current_candle is not None:
                rows = [dict(r) for r in full_data] + [
                    {k: v for k, v in current_candle.items() if k != 'Timestamp'}
                ]
            else:
                rows = None

        if rows is None:
            continue

        try:
            predict(pd.DataFrame(rows))
        except Exception as e:
            logging.error(f"predict_worker error: {e}")


def start_websocket():
    """Runs forever: connect, join channels, listen; reconnect if the connection drops."""
    global ws_client

    while True:
        sio = socketio.Client(
            reconnection=True,
            reconnection_delay=2,
            reconnection_delay_max=15,
        )
        ws_client = sio

        def join_channels():
            for ch in (CANDLE_CHANNEL, TRADES_CHANNEL):
                sio.emit('join', {'channelName': ch})
                logging.info(f"➡️  Joined channel: {ch}")

        @sio.event
        def connect():
            logging.info("✅ Connected to CoinDCX WebSocket!")
            join_channels()

        @sio.event
        def disconnect():
            logging.warning("⚠️  WebSocket disconnected")

        @sio.event
        def connect_error(*args):
            logging.error(f"WebSocket connect_error: {args}")

        @sio.on('candlestick')
        def on_candle(response):
            try:
                _log_raw('candlestick', response)
                d = _extract_dict(response, prefer_last=True)   # latest candle, not the oldest
                price = _get_price(d) if d else None
                if price is None:
                    _warn_limited('candle_noprice',
                                  f"candlestick message had no usable price: {str(response)[:300]}")
                    return
                enqueue_tick(price, _get_volume(d), "candle")
            except Exception as e:
                logging.error(f"🚨 candlestick handler error: {e} | {str(response)[:300]}")

        @sio.on('new-trade')
        def on_trade(response):
            try:
                _log_raw('new-trade', response)
                d = _extract_dict(response, prefer_last=True)
                price = _get_price(d) if d else None
                if price is None:
                    _warn_limited('trade_noprice',
                                  f"new-trade message had no usable price: {str(response)[:300]}")
                    return
                enqueue_tick(price, None, "trade", _get_trade_ts(d))
            except Exception as e:
                logging.error(f"🚨 new-trade handler error: {e} | {str(response)[:300]}")

        if DEBUG_WS:
            try:
                @sio.on('*')
                def catch_all(event, *args):
                    if event not in ('candlestick', 'new-trade'):
                        logging.info(f"[WS RAW] other event '{event}': {str(args)[:300]}")
            except Exception:
                pass

        try:
            sio.connect(SOCKET_ENDPOINT, transports=['websocket'])
            logging.info("🔄 WebSocket running...")
            sio.wait()
        except Exception as e:
            logging.error(f"🔥 WebSocket connection failed: {e}")
        finally:
            try:
                sio.disconnect()
            except Exception:
                pass

        logging.info("Reconnecting websocket in 3s...")
        time.sleep(3)


def fetch_rest_price():
    """Fallback: latest 1m candle close from the same public endpoint used for history."""
    now_ms = int(time.time() * 1000)
    url = (f"https://public.coindcx.com/market_data/candles?pair={PAIR}"
           f"&interval=1m&startTime={now_ms - 5 * 60 * 1000}&endTime={now_ms}")
    try:
        data = requests.get(url, timeout=10).json()
        if isinstance(data, list) and data:
            latest = max(data, key=lambda c: c.get('time', 0))
            px = float(latest['close'])
            return px if px > 0 else None
    except Exception as e:
        logging.error(f"REST price fallback failed: {e}")
    return None


def price_watchdog():
    """If the websocket goes quiet: (1) after STALE_AFTER s poll REST so the price keeps moving,
    (2) after RECONNECT_AFTER s force the websocket to reconnect."""
    using_fallback = False
    last_forced = 0.0

    while True:
        time.sleep(5)
        ref = max(last_ws_tick_time, _ws_started_at)
        idle = time.time() - ref

        if idle > STALE_AFTER:
            if not using_fallback:
                logging.warning(f"No websocket message for {idle:.0f}s - using REST price fallback")
                using_fallback = True
            px = fetch_rest_price()
            if px:
                enqueue_tick(px, None, "rest")

            if idle > RECONNECT_AFTER and (time.time() - last_forced) > RECONNECT_AFTER:
                logging.warning(f"No websocket message for {idle:.0f}s - forcing reconnect")
                last_forced = time.time()
                try:
                    if ws_client is not None:
                        ws_client.disconnect()   # sio.wait() returns -> start_websocket loop reconnects
                except Exception as e:
                    logging.error(f"Forced disconnect failed: {e}")
        elif using_fallback:
            logging.info("✅ Websocket messages are flowing again")
            using_fallback = False


# =============================================================================
# Flask endpoints
# =============================================================================
@app.route('/update', methods=['POST'])
@cross_origin()
def update():
    global lstm_mae
    data = request.get_json(silent=True) or {}
    if 'Updated' in data:
        if load_models(model=data['Updated']):
            return jsonify({'message': 'Update received'}), 200
        return jsonify({'error': 'Failed to load models'}), 400
    if 'LSTM' in data:
        lstm_mae = float(data['LSTM'])
        logging.info(f'LSTM MAE updated to {lstm_mae}')
        return jsonify({'message': f'LSTM MAE updated to {lstm_mae}'}), 200
    return jsonify({'error': 'Invalid request'}), 400


@app.route('/trade_logs', methods=['GET'])
@cross_origin()
def serve_trade_logs():
    positions_data = []
    with position_lock:
        for position in active_positions:
            positions_data.append({
                'id': position.id,
                'type': position.position_type,
                'entry_price': position.entry_price,
                'shares': position.shares,
                'notional': position.position_value,
                'invested': position.margin_used,
                'entry_time': position.entry_time.isoformat(),
                'target': position.target,
                'stop_loss': position.stop_loss,
                'exited': position.exited,
                'order_filled': position.order_filled,
                'pnl': position.pnl,
                'status': 'open' if not position.exited else 'closed'
            })

    return jsonify({
        'current_status': current_status,
        'active_positions': positions_data,
        'closed_positions': closed_trades[-50:],
        'global_logs': trade_log_global[-50:],
        'last_price': last_price,
        'price_age_sec': (time.time() - last_price_time) if last_price_time else None,
        'balance': {
            'current': get_balance(),
            'total_pnl': total_pnl,
            'total_fees': total_fees
        },
        'order_state': {
            'status': order_status,
            'last_trade_time': last_trade_time.isoformat() if last_trade_time else None
        },
        'mode': 'paper' if PAPER_TRADE else ('live' if LIVE_TRADING else 'dry_run')
    })


@app.route('/health', methods=['GET'])
@cross_origin()
def health():
    """Feed health: shows whether the websocket is alive and whether the price is moving."""
    now = time.time()
    return jsonify({
        'last_price': last_price,
        'price_age_sec': (now - last_price_time) if last_price_time else None,
        'ws_idle_sec': now - max(last_ws_tick_time, _ws_started_at),
        'trade_idle_sec': (now - last_trade_tick_time) if last_trade_tick_time else None,
        'queue_size': tick_queue.qsize(),
        'ws_connected': bool(ws_client is not None and getattr(ws_client, 'connected', False)),
        'rejecting_sources': {k: v['count'] for k, v in _reject_state.items()},
        'msg_counts': dict(_ws_msg_counts),
    })


@app.route('/account', methods=['GET'])
@cross_origin()
def account():
    """Detailed account breakdown - shows exactly where the capital is."""
    with position_lock:
        used_capital = sum(p.margin_used for p in active_positions if not p.exited)
        unrealized = 0.0
        for p in active_positions:
            if p.exited:
                continue
            px = float(last_price) if last_price else p.entry_price
            if p.position_type == "long":
                unrealized += (px - p.entry_price) * p.shares
            else:
                unrealized += (p.entry_price - px) * p.shares
        free_cash = paper_cash

    data = {
        'mode': 'paper' if PAPER_TRADE else ('live' if LIVE_TRADING else 'dry_run'),
        'initial_balance': INITIAL_BALANCE,
        'max_capital': MAX_CAPITAL,
        'position_size_pct': POSITION_SIZE_PCT,
        'equity': get_balance(),
        'realized_pnl': total_pnl,
        'unrealized_pnl': unrealized,
        'total_fees': total_fees,
        'invested_capital': used_capital,
        'last_price': last_price,
        'open_positions': len([p for p in active_positions if not p.exited]),
    }
    if PAPER_TRADE:
        data['free_cash'] = free_cash
        data['equity_check'] = free_cash + used_capital + unrealized
    return jsonify(data)


# =============================================================================
# Main
# =============================================================================
if __name__ == '__main__':
    if PAPER_TRADE:
        mode_str = "PAPER (simulated)"
    elif LIVE_TRADING:
        mode_str = "LIVE (real orders)"
    else:
        mode_str = "DRY RUN (real API, no orders)"

    logging.info(f"Initializing {PAIR} trading bot... Mode: {mode_str}")
    logging.info(f"Initial balance: {INITIAL_BALANCE} USDT | Max capital: {MAX_CAPITAL} USDT | "
                 f"No leverage | Position size: {POSITION_SIZE_PCT*100:.0f}% of usable capital")

    # Live mode requires a valid API + balance to start
    if LIVE_TRADING:
        try:
            live_bal = fetch_balance()
            logging.info(f"Live USDT balance: {live_bal:.2f} (bot will use at most {MAX_CAPITAL:.2f})")
        except Exception as e:
            logging.error(f"Could not fetch live balance: {e}")
            logging.error("Refusing to start in LIVE mode without a working balance/API connection.")
            sys.exit(1)
    else:
        logging.info(f"Paper starting cash: {paper_cash:.2f} USDT")

    load_models(model='LSTM')
    load_models(model='CNN')

    initial_data = fetch_initial_data()
    if initial_data is None or len(initial_data) < LOOKBACK + 50:
        logging.error("Not enough historical data to fit scalers. Exiting.")
        sys.exit(1)

    initialize_scalers(initial_data)
    full_data = (initial_data[['Open', 'High', 'Low', 'Close', 'Volume']]
                 .tail(HISTORY_KEEP).to_dict('records'))

    # reference price so the very first live tick is sanity-checked too
    last_price = float(initial_data['Close'].iloc[-1])
    last_price_time = time.time()
    logging.info(f"Initialized scalers with {len(initial_data)} data points | "
                 f"reference price: {last_price}")

    threading.Thread(
        target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    ).start()

    if LIVE_TRADING:
        threading.Thread(target=order_and_balance_update, daemon=True).start()

    # tick pipeline: workers first, then the feed
    threading.Thread(target=tick_worker, daemon=True).start()
    threading.Thread(target=predict_worker, daemon=True).start()
    threading.Thread(target=start_websocket, daemon=True).start()
    threading.Thread(target=price_watchdog, daemon=True).start()
    logging.info("Starting WebSocket connection...")
