import numpy as np
import time
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
import json
import requests
import datetime
from datetime import timedelta
import threading
import sys
from flask import Flask, request, jsonify
import talib
from pyts.image import GramianAngularField
import upstox_client
from tensorflow.nn import softmax
import tensorflow as tf
import ssl
import websockets
import asyncio
import nest_asyncio
import traceback
from flask_cors import CORS, cross_origin
import joblib
import warnings
warnings.filterwarnings('ignore')

# Feature lists for different models
LSTM_FEATURES = [
    'log_close', 'close_diff', 'rsi', 'mom',
    'ema_5', 'ema_10', 'ema_20', 'ema_50',
    'close_ema_5_ratio', 'close_ema_10_ratio',
    'close_ema_20_ratio', 'close_ema_50_ratio',
    'roc_5', 'roc_10', 'roc_15',
    'volatility_10', 'volatility_20'
]

CNN_FEATURES = LSTM_FEATURES.copy()  # Same as LSTM

SARIMAX_FEATURES = LSTM_FEATURES.copy()

# Apply nest_asyncio for Jupyter environments
nest_asyncio.apply()

# Global variables - Paper trading + Live trading options
order_status = 'complete'  # Initialize as complete to allow first trade
current_position = None
last_price = 0
app = Flask(__name__)
cors = CORS(app)
app.config['CORS_HEADERS'] = 'Content-Type'

# Model performance metrics
lstm_mae = 0
cnn_accuracy = 0
sarimax_mae = 0
g_current_status = "Initializing..."
predicted_next_close = 0

# Upstox configuration
UPSTOX_API_KEY = "5d4f0968-84a2-4db3-8622-0287bef615e8"
UPSTOX_ACCESS_TOKEN = "eyJ0eXAiOiJKV1QiLCJrZXlfaWQiOiJza192MS4wIiwiYWxnIjoiSFMyNTYifQ.eyJzdWIiOiIzMjc3NTkiLCJqdGkiOiI2OGU0ODUxOTQ2MjE2NDY5NDIwMDBmMjMiLCJpc011bHRpQ2xpZW50IjpmYWxzZSwiaXNQbHVzUGxhbiI6dHJ1ZSwiaWF0IjoxNzU5ODA2NzQ1LCJpc3MiOiJ1ZGFwaS1nYXRld2F5LXNlcnZpY2UiLCJleHAiOjE3NTk4NzQ0MDB9.fVF8OOzlONwyc97GQ6WQOgA2qzD80eJ2Qvgstl0pL0A"
INSTRUMENT_TOKEN_CE = "MCX_FO|465391"  # BANKNIFTY 54000 CE 30 SEP 25
INSTRUMENT_TOKEN_PE = "MCX_FO|465441"  # BANKNIFTY 54000 PE 30 SEP 25

# Price tracking for both instruments
ce_price = 0
pe_price = 0
ce_data = []
pe_data = []

# Trading variables
trade_log_global = []
recent_trades = []
current_status = 'Starting...'
lookback = 10  # For LSTM/CNN
sarimax_lookback = 60  # For SARIMAX (needs more data)
last_signal = 0
last_prediction_time = None

# Model globals
lstm_model = None
cnn_model = None
sarimax_model = None
lstm_scaler = None
target_scaler = None
cnn_scaler = None
exog_features = None

last_processed_minute = None
live_data = []

# Model predictions storage
model_predictions = {
    'lstm': {'signal': 0, 'confidence': 0.0, 'prediction': 0.0},
    'cnn': {'signal': 0, 'confidence': 0.0, 'class_prob': 0.0},
    'sarimax': {'signal': 0, 'confidence': 0.0, 'prediction': 0.0}
}

class PaperTradePosition:
    """Paper trading position with comprehensive fee calculation"""
    def __init__(self, position_type, entry_price, shares, predicted_move, instrument_token=None):
        self.position_type = position_type
        self.entry_price = entry_price
        self.shares = shares
        self.entry_time = datetime.datetime.now()
        self.stop_loss = None
        self.target = None
        self.predicted_move = predicted_move
        self.trade_logs = []
        self.exited = False
        self.instrument_token = instrument_token
        self.entry_fees = 0
        self.exit_fees = 0
        self.net_pnl = 0
        self.set_stop_target()
        self.calculate_entry_fees()
        
    def set_stop_target(self):
        """Set stop loss and target based on position type - 2% target, 1% stop-loss"""
        target_pct = 0.01  # 1% target
        stop_loss_pct = 0.005   # 1% stop loss
        
        if self.position_type == "long":
            self.target = self.entry_price * (1 + target_pct)
            self.stop_loss = self.entry_price * (1 - stop_loss_pct)
        else:
            self.target = self.entry_price * (1 - target_pct)
            self.stop_loss = self.entry_price * (1 + stop_loss_pct)

    def calculate_entry_fees(self):
        """Calculate all fees for entering position"""
        trade_value = self.entry_price * self.shares
        
        # Indian brokerage fee structure
        brokerage = 5  # Fixed Rs 5 for options
        exchange_charges = trade_value * 0.0000173  # 0.00173% of turnover
        sebi_charges = trade_value * 0.000001  # 0.0001% of turnover
        gst_base = brokerage + exchange_charges + sebi_charges
        gst = gst_base * 0.18  # 18% GST
        stamp_duty = trade_value * 0.00002  # 0.002% on buy orders
        
        self.entry_fees = brokerage + exchange_charges + sebi_charges + gst + stamp_duty
        
    def calculate_exit_fees(self, exit_price):
        """Calculate all fees for exiting position"""
        trade_value = exit_price * self.shares
        
        brokerage = 5  # Fixed Rs 5 for options
        exchange_charges = trade_value * 0.0000173  # 0.00173% of turnover
        sebi_charges = trade_value * 0.000001  # 0.0001% of turnover
        stt = trade_value * 0.0001  # 0.01% STT on sell
        gst_base = brokerage + exchange_charges + sebi_charges
        gst = gst_base * 0.18  # 18% GST
        
        self.exit_fees = brokerage + exchange_charges + sebi_charges + stt + gst
        return self.exit_fees

    def calculate_pnl(self, current_price):
        """Calculate current P&L including all fees"""
        if self.position_type == "long":
            gross_pnl = (current_price - self.entry_price) * self.shares
        else:
            gross_pnl = (self.entry_price - current_price) * self.shares
        
        # For unrealized P&L, estimate exit fees
        estimated_exit_fees = self.calculate_exit_fees(current_price)
        self.net_pnl = gross_pnl - self.entry_fees - estimated_exit_fees
        return self.net_pnl

    def to_dict(self):
        """Convert position to dictionary for API response"""
        return {
            'type': self.position_type,
            'entry_price': float(self.entry_price),
            'shares': int(self.shares),
            'entry_time': self.entry_time.isoformat(),
            'target': float(self.target),
            'stop_loss': float(self.stop_loss),
            'predicted_move': float(self.predicted_move),
            'trade_logs': self.trade_logs,
            'exited': self.exited,
            'instrument_token': self.instrument_token,
            'hold_time_minutes': (datetime.datetime.now() - self.entry_time).total_seconds() / 60,
            'entry_fees': float(self.entry_fees),
            'exit_fees': float(self.exit_fees),
            'net_pnl': float(self.net_pnl)
        }

class TradingBot:
    """Enhanced trading bot with both paper and live trading capabilities"""
    def __init__(self, balance=100000):
        self.balance = balance
        self.initial_balance = balance
        self.position = None
        self.entry_price = None
        self.stop_loss = None
        self.target = None
        self.shares = 0
        self.investment_per_trade = 40000
        self.last_order_time = None
        self.order_retry_delay = 60  # seconds between orders
        self.min_confidence_move = 0.0008
        self.max_hold_time = 30  # minutes
        self.current_instrument = None
        self.use_paper_trading = True  # Set to False for live trading
        
        # Performance tracking
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_fees_paid = 0
        self.largest_win = 0
        self.largest_loss = 0
        
        # Fee structure (Indian F&O)
        self.brokerage_fixed = 5
        self.gst_rate = 0.18
        self.stt_sell = 0.0001
        self.exchange_txn = 0.0000173
        self.stamp_duty = 0.00002
        self.sebi_charges = 0.000001

    def can_place_order(self):
        """Check if enough time has passed since last order"""
        if self.last_order_time is None:
            return True
        elapsed = (datetime.datetime.now() - self.last_order_time).total_seconds()
        return elapsed >= self.order_retry_delay

    def reset_order_status(self):
        """Reset order status after rejection/error"""
        global order_status
        order_status = 'complete'
        print("Order status reset to 'complete' after rejection/error")

    def calculate_fees(self, trade_value, side='entry'):
        """Calculate comprehensive trading fees"""
        brokerage = self.brokerage_fixed
        exchange = trade_value * self.exchange_txn
        sebi = trade_value * self.sebi_charges
        gst_base = brokerage + exchange + sebi
        gst = gst_base * self.gst_rate
        
        if side == 'entry':
            stamp = trade_value * self.stamp_duty
            stt = 0
        else:
            stamp = 0
            stt = trade_value * self.stt_sell
            
        total_fees = brokerage + exchange + sebi + gst + stamp + stt
        return total_fees

    def execute_trade(self, final_signal, ce_price, pe_price, ensemble_confidence, model_signals):
        """Execute trade with multi-model ensemble predictions and order tracking"""
        global trade_log_global, recent_trades, current_position, order_status
        
        if not self.can_place_order():
            return
        
        # Only proceed if order status allows (complete, rejected, or None)
        if order_status not in ['complete', 'rejected', None]:
            return
            
        trade_log = ""
        
        try:
            # Entry logic for CE (Call option) - bullish prediction
            if final_signal == 1 and self.position is None and ce_price > 0 and ensemble_confidence > 0.6:
                entry_price = ce_price
                self.shares = 35
                
                if not self.use_paper_trading:
                    # Live trading - place actual order
                    order_result = place_upstox_order(
                        INSTRUMENT_TOKEN_CE,
                        quantity=self.shares,
                        order_type="MARKET",
                        transaction_type="BUY",
                        product="I"
                    )
                    
                    self.last_order_time = datetime.datetime.now()
                    
                    if order_result['success']:
                        self.position = "long"
                        self.entry_price = entry_price
                        self.stop_loss = entry_price * 0.2
                        self.target = entry_price * 1.02
                        self.current_instrument = INSTRUMENT_TOKEN_CE
                        current_position = "long"
                        
                        trade_log = (f"LIVE TRADE ENTRY: Long CE @ {entry_price:.2f} | "
                                   f"Qty: {self.shares} | Target: {self.target:.2f} (+2%) | "
                                   f"SL: {self.stop_loss:.2f} (-1%) | "
                                   f"Ensemble Conf: {ensemble_confidence:.3f} | "
                                   f"Order ID: {order_result.get('order_id')} | "
                                   f"Signals [LSTM:{model_signals.get('lstm', 0):.0f}, "
                                   f"CNN:{model_signals.get('cnn', 0):.0f}, "
                                   f"SARIMAX:{model_signals.get('sarimax', 0):.0f}]")
                    else:
                        order_status = order_result.get('status', 'rejected')
                        print(f"CE Order failed: {order_result['message']}")
                        if order_status == 'rejected':
                            threading.Timer(self.order_retry_delay, self.reset_order_status).start()
                else:
                    # Paper trading
                    trade_value = entry_price * self.shares
                    entry_fees = self.calculate_fees(trade_value, side='entry')
                    
                    if self.balance >= entry_fees:
                        self.last_order_time = datetime.datetime.now()
                        self.position = "long"
                        self.entry_price = entry_price
                        self.stop_loss = entry_price * 0.2
                        self.target = entry_price * 1.02
                        self.current_instrument = INSTRUMENT_TOKEN_CE
                        current_position = "long"
                        
                        self.balance -= entry_fees
                        self.total_fees_paid += entry_fees
                        self.total_trades += 1
                        
                        trade_log = (f"PAPER TRADE ENTRY: Long CE @ {entry_price:.2f} | "
                                   f"Qty: {self.shares} | Value: {trade_value:.2f} | "
                                   f"Target: {self.target:.2f} (+2%) | SL: {self.stop_loss:.2f} (-1%) | "
                                   f"Ensemble Conf: {ensemble_confidence:.3f} | "
                                   f"Signals [LSTM:{model_signals.get('lstm', 0):.0f}, "
                                   f"CNN:{model_signals.get('cnn', 0):.0f}, "
                                   f"SARIMAX:{model_signals.get('sarimax', 0):.0f}] | "
                                   f"Entry Fee: {entry_fees:.2f} | Balance: {self.balance:.2f}")

            # Entry logic for PE (Put option) - bearish prediction
            elif final_signal == 2 and self.position is None and pe_price > 0 and ensemble_confidence > 0.6:
                entry_price = pe_price
                self.shares = 35
                
                if not self.use_paper_trading:
                    # Live trading - place actual order
                    order_result = place_upstox_order(
                        INSTRUMENT_TOKEN_PE,
                        quantity=self.shares,
                        order_type="MARKET",
                        transaction_type="BUY",
                        product="I"
                    )
                    
                    self.last_order_time = datetime.datetime.now()
                    
                    if order_result['success']:
                        self.position = "put"
                        self.entry_price = entry_price
                        self.stop_loss = entry_price * 0.2
                        self.target = entry_price * 1.01
                        self.current_instrument = INSTRUMENT_TOKEN_PE
                        current_position = "put"
                        
                        trade_log = (f"LIVE TRADE ENTRY: Long PE @ {entry_price:.2f} | "
                                   f"Qty: {self.shares} | Target: {self.target:.2f} (+2%) | "
                                   f"SL: {self.stop_loss:.2f} (-1%) | "
                                   f"Ensemble Conf: {ensemble_confidence:.3f} | "
                                   f"Order ID: {order_result.get('order_id')} | "
                                   f"Signals [LSTM:{model_signals.get('lstm', 0):.0f}, "
                                   f"CNN:{model_signals.get('cnn', 0):.0f}, "
                                   f"SARIMAX:{model_signals.get('sarimax', 0):.0f}]")
                    else:
                        order_status = order_result.get('status', 'rejected')
                        print(f"PE Order failed: {order_result['message']}")
                        if order_status == 'rejected':
                            threading.Timer(self.order_retry_delay, self.reset_order_status).start()
                else:
                    # Paper trading
                    trade_value = entry_price * self.shares
                    entry_fees = self.calculate_fees(trade_value, side='entry')
                    
                    if self.balance >= entry_fees:
                        self.last_order_time = datetime.datetime.now()
                        self.position = "put"
                        self.entry_price = entry_price
                        self.stop_loss = entry_price * 0.2
                        self.target = entry_price * 1.01
                        self.current_instrument = INSTRUMENT_TOKEN_PE
                        current_position = "put"
                        
                        self.balance -= entry_fees
                        self.total_fees_paid += entry_fees
                        self.total_trades += 1
                        
                        trade_log = (f"PAPER TRADE ENTRY: Long PE @ {entry_price:.2f} | "
                                   f"Qty: {self.shares} | Value: {trade_value:.2f} | "
                                   f"Target: {self.target:.2f} (+2%) | SL: {self.stop_loss:.2f} (-1%) | "
                                   f"Ensemble Conf: {ensemble_confidence:.3f} | "
                                   f"Signals [LSTM:{model_signals.get('lstm', 0):.0f}, "
                                   f"CNN:{model_signals.get('cnn', 0):.0f}, "
                                   f"SARIMAX:{model_signals.get('sarimax', 0):.0f}] | "
                                   f"Entry Fee: {entry_fees:.2f} | Balance: {self.balance:.2f}")
            
            # Exit logic
            elif self.position and order_status in ['complete', None]:
                current_price = ce_price if self.current_instrument == INSTRUMENT_TOKEN_CE else pe_price
                
                if current_price <= 0:
                    return
                
                should_exit = False
                exit_reason = ""
                
                # Check exit conditions
                if current_price >= self.target:
                    should_exit = True
                    exit_reason = "TARGET HIT"
                elif current_price <= self.stop_loss:
                    should_exit = True
                    exit_reason = "STOP LOSS HIT"
                
                if should_exit:
                    if not self.use_paper_trading:
                        # Live trading - place exit order
                        order_result = place_upstox_order(
                            self.current_instrument,
                            quantity=self.shares,
                            order_type="MARKET",
                            transaction_type="SELL",
                            product="I"
                        )
                        
                        self.last_order_time = datetime.datetime.now()
                        
                        if order_result['success']:
                            pnl = (current_price - self.entry_price) * self.shares
                            instrument_type = "CE" if self.current_instrument == INSTRUMENT_TOKEN_CE else "PE"
                            
                            self.position = None
                            self.current_instrument = None
                            current_position = None
                            
                            trade_log = f"LIVE TRADE EXIT {instrument_type} ({exit_reason}): {self.entry_price:.2f} → {current_price:.2f} | PnL: {pnl:+.2f} | Order ID: {order_result.get('order_id')}"
                        else:
                            order_status = order_result.get('status', 'rejected')
                            print(f"Exit order failed: {order_result['message']}")
                            if order_status == 'rejected':
                                threading.Timer(self.order_retry_delay, self.reset_order_status).start()
                    else:
                        # Paper trading - immediate exit
                        exit_price = current_price
                        trade_value = exit_price * self.shares
                        exit_fees = self.calculate_fees(trade_value, side='exit')
                        
                        gross_pnl = (exit_price - self.entry_price) * self.shares
                        net_pnl = gross_pnl - exit_fees
                        price_change_pct = ((exit_price - self.entry_price) / self.entry_price) * 100
                        
                        self.balance += gross_pnl - exit_fees
                        self.total_fees_paid += exit_fees
                        
                        if net_pnl > 0:
                            self.winning_trades += 1
                            if net_pnl > self.largest_win:
                                self.largest_win = net_pnl
                        else:
                            self.losing_trades += 1
                            if net_pnl < self.largest_loss:
                                self.largest_loss = net_pnl
                        
                        instrument_traded = "CE" if self.current_instrument == INSTRUMENT_TOKEN_CE else "PE"
                        self.position = None
                        self.current_instrument = None
                        current_position = None
                        
                        trade_log = (f"PAPER TRADE EXIT {instrument_traded} ({exit_reason}): "
                                   f"{self.entry_price:.2f} → {exit_price:.2f} ({price_change_pct:+.2f}%) | "
                                   f"Gross P&L: {gross_pnl:+.2f} | Exit Fee: {exit_fees:.2f} | "
                                   f"Net P&L: {net_pnl:+.2f} | Balance: {self.balance:.2f}")

            # Log the trade
            if trade_log:
                print(f"\n{trade_log}")
                trade_log_global.append({
                    'timestamp': datetime.datetime.now().isoformat(),
                    'message': trade_log
                })
                
                # Write to log file
                log_filename = "ensemble_live_trade_logs.txt" if not self.use_paper_trading else "ensemble_paper_trade_logs.txt"
                with open(log_filename, "a") as log_file:
                    log_file.write(f"{datetime.datetime.now().isoformat()} - {trade_log}\n")

        except Exception as e:
            print(f"Error in execute_trade: {e}")
            order_status = 'error'
            threading.Timer(self.order_retry_delay, self.reset_order_status).start()
            traceback.print_exc()

    def get_performance_stats(self):
        """Get comprehensive performance statistics"""
        total_return = self.balance - self.initial_balance
        return_pct = (total_return / self.initial_balance) * 100 if self.initial_balance > 0 else 0
        win_rate = (self.winning_trades / self.total_trades * 100) if self.total_trades > 0 else 0
        
        return {
            'initial_balance': float(self.initial_balance),
            'current_balance': float(self.balance),
            'total_return': float(total_return),
            'return_percentage': float(return_pct),
            'total_trades': int(self.total_trades),
            'winning_trades': int(self.winning_trades),
            'losing_trades': int(self.losing_trades),
            'win_rate': float(win_rate),
            'total_fees_paid': float(self.total_fees_paid),
            'largest_win': float(self.largest_win),
            'largest_loss': float(self.largest_loss)
        }

def get_upstox_config():
    """Get Upstox API configuration"""
    configuration = upstox_client.Configuration()
    configuration.access_token = UPSTOX_ACCESS_TOKEN
    configuration.api_key = UPSTOX_API_KEY
    return configuration

def place_upstox_order(instrument_token, quantity=35, 
                      order_type="MARKET", transaction_type="BUY", 
                      product="I", price=0, trigger_price=0):
    print("PLACE UPSTOX ORDER")
    """Place order via Upstox API"""
    
    API_URL = "https://api.upstox.com/v2/order/place"
    
    order_payload = {
        "quantity": quantity,
        "product": product,
        "validity": "DAY",
        "instrument_token": instrument_token,
        "order_type": order_type,
        "transaction_type": transaction_type,
        "price": 0,
        "disclosed_quantity": 0,
        "trigger_price": 0,
        "is_amo": False,
        "intraday_leverage": 5
    }
    
    try:
        response = requests.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {UPSTOX_ACCESS_TOKEN}",
                "Api-Version": "2.0",
                "Content-Type": "application/json"
            },
            json=order_payload,
            timeout=5
        )
        
        print(f"Order response: {response.text}")
        
        if response.status_code == 200:
            return {
                'success': True,
                'order_id': response.json()['data']['order_id'],
                'status': 'placed',
                'message': 'Order placed successfully'
            }
        else:
            error = response.json()
            return {
                'success': False,
                'error_code': error.get('error_code'),
                'message': error.get('message', 'Unknown error'),
                'details': error.get('errors', []),
                'status': 'rejected'
            }
        
    except requests.exceptions.RequestException as e:
        return {
            'success': False,
            'message': f"Connection error: {str(e)}",
            'status': 'error'
        }

def get_upstox_funds():
    """Fetch current balance from Upstox"""
    url = "https://api.upstox.com/v2/user/get-funds-and-margin"
    headers = {
        'Accept': 'application/json',
        'Authorization': f'Bearer {UPSTOX_ACCESS_TOKEN}',
        'Api-Version': '2.0'
    }
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()
        
        if 'data' in data and 'equity' in data['data']:
            available_funds = float(data['data']['equity']['available_margin'])
            return available_funds
        else:
            print("Could not find balance in response")
            return None
            
    except requests.exceptions.RequestException as e:
        print(f"Error fetching balance: {e}")
        return None

async def fetch_order_updates():
    """WebSocket connection for order status updates"""
    global order_status, current_position
    
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE

    while True:
        try:
            configuration = get_upstox_config()
            websocket_api = upstox_client.WebsocketApi(upstox_client.ApiClient(configuration))
            auth_response = websocket_api.get_portfolio_stream_feed_authorize("2.0")
            
            if not auth_response.data or not auth_response.data.authorized_redirect_uri:
                print("Failed to authorize order updates WebSocket")
                await asyncio.sleep(10)
                continue
            
            print(f"Connecting to order updates at: {auth_response.data.authorized_redirect_uri}")
            
            async with websockets.connect(
                auth_response.data.authorized_redirect_uri,
                ssl=ssl_context
            ) as websocket:
                print('Order updates connection established')
                while True:
                    try:
                        message = await websocket.recv()
                        order_data = json.loads(message)
                        print(f"Raw order update: {order_data}")
                        
                        if 'status' in order_data:
                            new_status = order_data['status'].lower()
                            if new_status in ['complete', 'rejected', 'cancelled', 'error']:
                                order_status = new_status
                                print(f"Order status updated to: {order_status}")
                                
                                if new_status == 'rejected':
                                    print(f"Order rejected. Reason: {order_data.get('message', 'Unknown')}")
                                    trading_bot.reset_order_status()
                            
                            if new_status == 'complete':
                                if 'transaction_type' in order_data:
                                    if order_data['transaction_type'].lower() == 'buy':
                                        current_position = "long"
                                    elif order_data['transaction_type'].lower() == 'sell':
                                        if trading_bot.position == "put":
                                            current_position = None
                                        else:
                                            current_position = "put"
                    
                    except websockets.exceptions.ConnectionClosed:
                        print("Order updates connection closed")
                        break
                    except Exception as e:
                        print(f"Error processing order update: {e}")
                        await asyncio.sleep(1)
                        
        except Exception as e:
            print(f"Failed to establish order updates connection: {e}")
            await asyncio.sleep(10)

def run_order_updates():
    """Run order updates in asyncio loop"""
    asyncio.run(fetch_order_updates())

def load_all_models():
    """Load all three ML models (LSTM, CNN, SARIMAX)"""
    global lstm_model, cnn_model, sarimax_model, lstm_scaler, target_scaler, cnn_scaler, exog_features
    
    models_loaded = {'lstm': False, 'cnn': False, 'sarimax': False}
    
    try:
        # Load LSTM model
        lstm_model = load_model("lstm_model_upstox_optimized.h5", compile=False)
        models_loaded['lstm'] = True
        print("LSTM model loaded successfully")
        
    except Exception as e:
        print(f"Error loading LSTM model: {e}")
        lstm_model = None

    try:
        # Load CNN model
        cnn_model = load_model("cnn_model_upstox_optimized.h5", compile=False)
        models_loaded['cnn'] = True
        print("CNN model loaded successfully")
        
    except Exception as e:
        print(f"Error loading CNN model: {e}")
        cnn_model = None

    try:
        # Load SARIMAX model
        sarimax_model = joblib.load('sarimax_model_upstox_optimized.h5')
        exog_features = joblib.load('exog_features.pkl')
        models_loaded['sarimax'] = True
        print("SARIMAX model loaded successfully")
        
    except Exception as e:
        print(f"Error loading SARIMAX model: {e}")
        sarimax_model = None
        exog_features = None

    # Initialize scalers
    try:
        lstm_scaler = RobustScaler()
        target_scaler = MinMaxScaler()
        cnn_scaler = MinMaxScaler(feature_range=(-1, 1))
        print("Scalers initialized successfully")
    except Exception as e:
        print(f"Error initializing scalers: {e}")

    return models_loaded

def fetch_and_preprocess_data():
    """Fetch historical data and preprocess it for all models"""
    access_token = UPSTOX_ACCESS_TOKEN
    instrument_key = INSTRUMENT_TOKEN_CE  # Use CE as primary for data fetching
    interval = "1minute"
    
    to_date = datetime.datetime.now().strftime('%Y-%m-%d')
    from_date = (datetime.datetime.now() - datetime.timedelta(days=10)).strftime('%Y-%m-%d')
    
    url = f"https://api.upstox.com/v2/historical-candle/{instrument_key}/{interval}/{to_date}/{from_date}"
   
    headers = {
        'Accept': 'application/json',
        'Authorization': f'Bearer {access_token}'
    }
    
    try:
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            # Create DataFrame from response
            data = pd.DataFrame(response.json()['data']['candles'], 
                              columns=['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume', 'Extra'])
            
            # Convert to proper types
            data['Datetime'] = pd.to_datetime(data['Datetime'])
            data[['Open', 'High', 'Low', 'Close', 'Volume']] = data[['Open', 'High', 'Low', 'Close', 'Volume']].astype(float)
            
            # Calculate all required features for all models
            data = calculate_all_indicators(data)
            
            return data
        else:
            print(f"Failed to fetch data: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

def calculate_all_indicators(data):
    """Calculate technical indicators required for all models"""
    try:
        # Basic transformations
        data['log_close'] = np.log(data['Close'])
        data['close_diff'] = data['Close'].diff()
        data['returns'] = data['Close'].pct_change()
        
        # Momentum indicators
        data['rsi'] = talib.RSI(data['Close'], timeperiod=14)
        data['mom'] = talib.MOM(data['Close'], timeperiod=10)
        
        # Moving averages
        data['ema_5'] = talib.EMA(data['Close'], timeperiod=5)
        data['ema_10'] = talib.EMA(data['Close'], timeperiod=10)
        data['ema_20'] = talib.EMA(data['Close'], timeperiod=20)
        data['ema_50'] = talib.EMA(data['Close'], timeperiod=50)
        
        # Price/EMA ratios
        data['close_ema_5_ratio'] = data['Close'] / data['ema_5']
        data['close_ema_10_ratio'] = data['Close'] / data['ema_10']
        data['close_ema_20_ratio'] = data['Close'] / data['ema_20']
        data['close_ema_50_ratio'] = data['Close'] / data['ema_50']
        
        # Rate of Change
        data['roc_5'] = talib.ROC(data['Close'], timeperiod=5)
        data['roc_10'] = talib.ROC(data['Close'], timeperiod=10)
        data['roc_15'] = talib.ROC(data['Close'], timeperiod=15)
        
        # Volatility
        data['volatility_10'] = data['returns'].rolling(10).std()
        data['volatility_20'] = data['returns'].rolling(20).std()
        
        # Volume indicators (for SARIMAX)
        data['volume_sma'] = data['Volume'].rolling(10).mean()
        data['volume_ratio'] = data['Volume'] / data['volume_sma']
        
        # Fill any NaN values
        data.ffill(inplace=True)
        data.bfill(inplace=True)
        data.fillna(0, inplace=True)
        
        return data
    except Exception as e:
        print(f"Error calculating indicators: {e}")
        return data

def predict_lstm(price_data, current_price):
    """Make prediction using LSTM model"""
    global model_predictions
    
    try:
        if lstm_model is None or len(price_data) < lookback:
            model_predictions['lstm'] = {'signal': 0, 'confidence': 0.0, 'prediction': current_price}
            return

        # Create DataFrame with basic price data
        df = pd.DataFrame({
            'Close': price_data[-lookback:],
            'Open': price_data[-lookback:],
            'High': price_data[-lookback:],
            'Low': price_data[-lookback:],
            'Volume': [1] * len(price_data[-lookback:])
        })
        
        # Calculate technical indicators
        df = calculate_all_indicators(df)
        
        # Extract features
        feature_data = df[LSTM_FEATURES].values
        
        # Scale data
        lstm_scaler_temp = RobustScaler()
        lstm_scaled = lstm_scaler_temp.fit_transform(feature_data)
        
        # Prepare input for LSTM
        lstm_X = lstm_scaled.reshape(1, lookback, len(LSTM_FEATURES))
        
        # Make prediction
        predicted_scaled = lstm_model.predict(lstm_X, verbose=0)[0][0]
        
        # Scale back
        target_scaler_temp = MinMaxScaler()
        close_prices = df['Close'].values.reshape(-1, 1)
        target_scaler_temp.fit(close_prices)
        predicted_price = target_scaler_temp.inverse_transform([[predicted_scaled]])[0][0]
        
        # Calculate confidence and signal
        price_diff = predicted_price - current_price
        confidence = min(0.95, max(0.5, abs(price_diff / current_price) * 10))
        
        signal = 0
        if price_diff > current_price * 0.002:  # 0.2% threshold
            signal = 1  # Bullish
        elif price_diff < -current_price * 0.002:
            signal = -1  # Bearish
            
        model_predictions['lstm'] = {
            'signal': signal,
            'confidence': confidence,
            'prediction': predicted_price
        }
        
    except Exception as e:
        print(f"LSTM prediction error: {e}")
        model_predictions['lstm'] = {'signal': 0, 'confidence': 0.0, 'prediction': current_price}

def predict_cnn(price_data, current_price):
    """Make prediction using CNN model"""
    global model_predictions
    
    try:
        if cnn_model is None or len(price_data) < lookback:
            model_predictions['cnn'] = {'signal': 0, 'confidence': 0.0, 'class_prob': 0.5}
            return

        # Create DataFrame with basic price data
        df = pd.DataFrame({
            'Close': price_data[-lookback:],
            'Open': price_data[-lookback:],
            'High': price_data[-lookback:],
            'Low': price_data[-lookback:],
            'Volume': [1] * len(price_data[-lookback:])
        })
        
        # Calculate technical indicators
        df = calculate_all_indicators(df)
        
        # Extract features
        feature_data = df[CNN_FEATURES].values
        
        # Scale data
        cnn_scaler_temp = MinMaxScaler(feature_range=(-1, 1))
        cnn_values = cnn_scaler_temp.fit_transform(feature_data)
        
        # Create GAF images
        gaf = GramianAngularField(method="summation", image_size=lookback)
        gaf_images = gaf.fit_transform(cnn_values.T)
        
        # Prepare input for CNN
        cnn_X = gaf_images.transpose(1, 2, 0)[np.newaxis, ...]
        
        # Make prediction
        cnn_pred = cnn_model.predict(cnn_X, verbose=0)
        predicted_class = np.argmax(cnn_pred, axis=1)[0]
        class_probabilities = softmax(cnn_pred).numpy()[0]
        class_prob = class_probabilities[predicted_class]
        
        # Convert class to signal
        signal = 0
        if predicted_class == 1 and class_prob > 0.6:  # Bullish class
            signal = 1
        elif predicted_class == 2 and class_prob > 0.6:  # Bearish class
            signal = -1
            
        model_predictions['cnn'] = {
            'signal': signal,
            'confidence': class_prob,
            'class_prob': class_prob
        }
        
    except Exception as e:
        print(f"CNN prediction error: {e}")
        model_predictions['cnn'] = {'signal': 0, 'confidence': 0.0, 'class_prob': 0.5}

def predict_sarimax(price_data, current_price):
    """Make prediction using SARIMAX model"""
    global model_predictions
    
    try:
        if sarimax_model is None or len(price_data) < sarimax_lookback:
            model_predictions['sarimax'] = {'signal': 0, 'confidence': 0.0, 'prediction': current_price}
            return

        # Create DataFrame with extended price data for better feature calculation
        df = pd.DataFrame({
            'Close': price_data[-sarimax_lookback:],
            'Open': price_data[-sarimax_lookback:],  # Use Close as proxy for missing OHLCV
            'High': price_data[-sarimax_lookback:],
            'Low': price_data[-sarimax_lookback:],
            'Volume': [1000] * len(price_data[-sarimax_lookback:])  # Dummy volume
        })
        
        # Calculate ALL required features to match the original 17 features
        df['log_close'] = np.log(df['Close'])
        df['close_diff'] = df['Close'].diff()
        df['returns'] = df['Close'].pct_change()
        
        # Use talib for technical indicators (since we have OHLC now)
        try:
            df['rsi'] = talib.RSI(df['Close'].values, timeperiod=14)
            df['mom'] = talib.MOM(df['Close'].values, timeperiod=10)
            df['ema_5'] = talib.EMA(df['Close'].values, timeperiod=5)
            df['ema_10'] = talib.EMA(df['Close'].values, timeperiod=10)
            df['ema_20'] = talib.EMA(df['Close'].values, timeperiod=20)
            df['ema_50'] = talib.EMA(df['Close'].values, timeperiod=50)
            df['roc_5'] = talib.ROC(df['Close'].values, timeperiod=5)
            df['roc_10'] = talib.ROC(df['Close'].values, timeperiod=10)
            df['roc_15'] = talib.ROC(df['Close'].values, timeperiod=15)
        except:
            # Fallback to pandas calculations if talib fails
            df['rsi'] = calculate_rsi_pandas(df['Close'], 14)
            df['mom'] = df['Close'].pct_change(10) * 100
            df['ema_5'] = df['Close'].ewm(span=5).mean()
            df['ema_10'] = df['Close'].ewm(span=10).mean()
            df['ema_20'] = df['Close'].ewm(span=20).mean()
            df['ema_50'] = df['Close'].ewm(span=50).mean()
            df['roc_5'] = df['Close'].pct_change(5) * 100
            df['roc_10'] = df['Close'].pct_change(10) * 100
            df['roc_15'] = df['Close'].pct_change(15) * 100
        
        # Price/EMA ratios
        df['close_ema_5_ratio'] = df['Close'] / df['ema_5']
        df['close_ema_10_ratio'] = df['Close'] / df['ema_10']
        df['close_ema_20_ratio'] = df['Close'] / df['ema_20']
        df['close_ema_50_ratio'] = df['Close'] / df['ema_50']
        
        # Volatility measures
        df['volatility_10'] = df['returns'].rolling(10).std()
        df['volatility_20'] = df['returns'].rolling(20).std()
        
        # Fill NaN values
        df.fillna(method='ffill', inplace=True)
        df.fillna(method='bfill', inplace=True)
        df.fillna(0, inplace=True)
        
        # Create comprehensive feature list that matches model's expectation
        if exog_features is not None and len(exog_features) == 17:
            expected_features = exog_features
        else:
            # Fallback: Create expected 17 features based on SARIMAX_FEATURES
            expected_features = SARIMAX_FEATURES.copy()
            # Add additional features to reach 17 if needed
            additional_features = [
                'volume_sma', 'volume_ratio', 'returns', 'close_diff', 
                'High', 'Low', 'Open', 'Volume'
            ]
            for feat in additional_features:
                if feat not in expected_features and len(expected_features) < 17:
                    expected_features.append(feat)
            # Ensure exactly 17 features
            while len(expected_features) < 17:
                expected_features.append(f'dummy_feature_{len(expected_features)}')
        
        # Create feature array matching the expected features exactly
        feature_values = []
        for feature in expected_features:
            if feature in df.columns:
                feature_values.append(df[feature].iloc[-1])
            elif feature.startswith('dummy_feature'):
                feature_values.append(0.0)  # Dummy features get zero
            else:
                # Provide sensible defaults for any missing features
                if 'ratio' in feature.lower():
                    feature_values.append(1.0)
                elif 'rsi' in feature.lower():
                    feature_values.append(50.0)
                elif 'volatility' in feature.lower():
                    feature_values.append(0.01)
                elif 'ema' in feature.lower():
                    feature_values.append(current_price)
                elif 'roc' in feature.lower():
                    feature_values.append(0.0)
                elif 'mom' in feature.lower():
                    feature_values.append(0.0)
                elif 'volume' in feature.lower():
                    feature_values.append(1000.0)
                elif feature in ['High', 'Low', 'Open', 'Close']:
                    feature_values.append(current_price)
                else:
                    feature_values.append(0.0)
        
        # Ensure we have exactly 17 features
        if len(feature_values) < 17:
            feature_values.extend([0.0] * (17 - len(feature_values)))
        elif len(feature_values) > 17:
            feature_values = feature_values[:17]
        
        # Create properly shaped exog array
        latest_exog = np.array(feature_values).reshape(1, -1)
        
        # Make forecast
        forecast_result = sarimax_model.forecast(steps=1, exog=latest_exog)
        predicted_price = forecast_result.iloc[0] if hasattr(forecast_result, 'iloc') else forecast_result[0]
        
        # Calculate confidence and signal
        price_diff = predicted_price - current_price
        recent_volatility = df['volatility_10'].iloc[-1] if not df['volatility_10'].empty else 0.01
        
        if recent_volatility > 0:
            confidence = min(0.95, max(0.5, abs(price_diff / current_price) / (recent_volatility * 2)))
        else:
            confidence = 0.6 if abs(price_diff) > current_price * 0.001 else 0.5
        
        signal = 0
        min_move_threshold = current_price * 0.002  # 0.2% minimum move
        
        if abs(price_diff) > min_move_threshold:
            if price_diff > 0:
                signal = 1  # Bullish
            else:
                signal = -1  # Bearish
                
        model_predictions['sarimax'] = {
            'signal': signal,
            'confidence': confidence,
            'prediction': predicted_price
        }
        
    except Exception as e:
        print(f"SARIMAX prediction error: {e}")
        model_predictions['sarimax'] = {'signal': 0, 'confidence': 0.0, 'prediction': current_price}
        
def calculate_rsi_pandas(prices, window=14):
    """Calculate RSI using pandas when talib is not available"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def ensemble_signal_generation(current_price):
    """Generate final trading signal using consensus of all three models"""
    try:
        # Only proceed if order status allows
        if order_status not in ['complete', 'rejected', None]:
            return 0, 0.5, {'lstm': 0, 'cnn': 0, 'sarimax': 0, 'bullish_votes': 0, 'bearish_votes': 0}
            
        # Get individual model predictions
        lstm_signal = model_predictions['lstm']['signal']
        lstm_conf = model_predictions['lstm']['confidence']
        
        cnn_signal = model_predictions['cnn']['signal']
        cnn_conf = model_predictions['cnn']['confidence']
        
        sarimax_signal = model_predictions['sarimax']['signal']
        sarimax_conf = model_predictions['sarimax']['confidence']
        
        # Count votes for each direction
        bullish_votes = 0
        bearish_votes = 0
        
        if lstm_signal == 1:
            bullish_votes += 1
        elif lstm_signal == -1:
            bearish_votes += 1
            
        if cnn_signal == 1:
            bullish_votes += 1
        elif cnn_signal == -1:
            bearish_votes += 1
            
        if sarimax_signal == 1:
            bullish_votes += 1
        elif sarimax_signal == -1:
            bearish_votes += 1
        
        # Calculate consensus confidence (average of all model confidences)
        total_confidence = lstm_conf + cnn_conf + sarimax_conf
        ensemble_confidence = total_confidence / 3 if total_confidence > 0 else 0.5
        
        # Determine final signal based on consensus
        final_signal = 0
        
        # Unanimous bullish consensus (all 3 models agree)
        if bullish_votes == 3 and ensemble_confidence > 0.6:
            final_signal = 1  # Strong bullish - Buy CE
        
        # Unanimous bearish consensus (all 3 models agree)
        elif bearish_votes == 3 and ensemble_confidence > 0.6:
            final_signal = 2  # Strong bearish - Buy PE
        
        # Majority bullish (2 out of 3 models agree)
        elif bullish_votes == 2 and ensemble_confidence > 0.65:
            final_signal = 1  # Moderate bullish - Buy CE
        
        # Majority bearish (2 out of 3 models agree)
        elif bearish_votes == 2 and ensemble_confidence > 0.65:
            final_signal = 2  # Moderate bearish - Buy PE
        
        # No consensus or weak confidence
        else:
            final_signal = 0  # No trade
        
        # Model signals for logging
        model_signals = {
            'lstm': lstm_signal,
            'cnn': cnn_signal,
            'sarimax': sarimax_signal,
            'bullish_votes': bullish_votes,
            'bearish_votes': bearish_votes
        }
        
        return final_signal, ensemble_confidence, model_signals
        
    except Exception as e:
        print(f"Ensemble signal generation error: {e}")
        return 0, 0.5, {'lstm': 0, 'cnn': 0, 'sarimax': 0, 'bullish_votes': 0, 'bearish_votes': 0}

def update_status_ensemble(ce_price, pe_price, final_signal, ensemble_confidence, model_signals):
    """Update status with ensemble model information"""
    global current_status, g_current_status, last_prediction_time, trading_bot
    
    last_prediction_time = datetime.datetime.now()
    
    # Fetch live balance if not using paper trading
    if not trading_bot.use_paper_trading:
        live_balance = get_upstox_funds()
        if live_balance is not None:
            trading_bot.balance = live_balance
    
    stats = trading_bot.get_performance_stats()
    
    # Get vote counts from model_signals
    bullish_votes = model_signals.get('bullish_votes', 0)
    bearish_votes = model_signals.get('bearish_votes', 0)
    
    # Individual model statuses with votes
    lstm_status = f"L:{model_predictions['lstm']['signal']}({model_predictions['lstm']['confidence']:.2f})"
    cnn_status = f"C:{model_predictions['cnn']['signal']}({model_predictions['cnn']['confidence']:.2f})"
    sarimax_status = f"S:{model_predictions['sarimax']['signal']}({model_predictions['sarimax']['confidence']:.2f})"
    
    # Trading mode indicator
    mode_indicator = "LIVE" if not trading_bot.use_paper_trading else "PAPER"
    balance_str = f"{trading_bot.balance:.2f}" if trading_bot.use_paper_trading else "Live"
    
    current_status = (
        f"CE: {ce_price:.2f} | PE: {pe_price:.2f} | "
        f"Balance: {balance_str} ({stats['return_percentage']:+.1f}%) | "
        f"Position: {trading_bot.position or 'None'} | "
        f"Trades: {stats['total_trades']} (W:{stats['winning_trades']}/L:{stats['losing_trades']}) | "
        f"WinRate: {stats['win_rate']:.1f}% | "
        f"Final Signal: {final_signal} (Conf: {ensemble_confidence:.3f}) | "
        f"Votes: ↑{bullish_votes}/↓{bearish_votes} | "
        f"Models: [{lstm_status}, {cnn_status}, {sarimax_status}] | "
        f"Order: {order_status} | "
        f"ENSEMBLE {mode_indicator} | Target: 2% | SL: 1% | "
        f"Time: {datetime.datetime.now().strftime('%H:%M:%S')}"
    )
    
    g_current_status = current_status
    return current_status

def predict_with_ensemble(price_data, ce_price, pe_price):
    """Make predictions using all three models and generate ensemble signal"""
    try:
        global current_status, predicted_next_close, last_price, g_current_status, last_signal
        
        if len(price_data) < lookback:
            error_msg = f"Error: Not enough data points (have {len(price_data)}, need {lookback})"
            print(error_msg)
            g_current_status = error_msg
            return

        current_price = price_data[-1]
        last_price = current_price

        # Make predictions with all three models
        predict_lstm(price_data, current_price)
        predict_cnn(price_data, current_price)
        predict_sarimax(price_data, current_price)
        
        # Generate ensemble signal
        final_signal, ensemble_confidence, model_signals = ensemble_signal_generation(current_price)
        
        # Update predicted_next_close with ensemble average
        lstm_pred = model_predictions['lstm']['prediction']
        sarimax_pred = model_predictions['sarimax']['prediction']
        predicted_next_close = (lstm_pred + sarimax_pred) / 2
        
        last_signal = final_signal

        # Execute trade
        trading_bot.execute_trade(final_signal, ce_price, pe_price, ensemble_confidence, model_signals)

        # Update status
        update_status_ensemble(ce_price, pe_price, final_signal, ensemble_confidence, model_signals)
        
    except Exception as e:
        error_msg = f"Critical error in predict_with_ensemble(): {str(e)}"
        print(f"\n{error_msg}")
        g_current_status = error_msg
        traceback.print_exc()

def start_websocket():
    """Start WebSocket connection for real-time price data"""
    global live_data, g_current_status, ce_price, pe_price, ce_data, pe_data
    tick_count = 0
    ce_tick_count = 0
    pe_tick_count = 0

    def on_error(error):
        print(f"WebSocket error: {error}")
        g_current_status = f"WebSocket error: {error}"

    def on_message(message):
        global live_data, last_price, g_current_status, ce_price, pe_price, ce_data, pe_data
        nonlocal tick_count, ce_tick_count, pe_tick_count

        try:
            if isinstance(message, dict):
                message = json.dumps(message)
            data = json.loads(message)
            
            # Ignore market info messages
            if 'type' in data and data['type'] == 'market_info':
                return
                
            # Process feeds for both instruments
            if 'feeds' in data:
                # Process CE data
                ce_feed = data['feeds'].get(INSTRUMENT_TOKEN_CE, {})
                if ce_feed and 'fullFeed' in ce_feed:
                    try:
                        ce_ltp = ce_feed.get('fullFeed', {}).get('marketFF', {}).get('ltpc', {}).get('ltp')
                        if ce_ltp is not None:
                            ce_price = float(ce_ltp)
                            ce_tick_count += 1
                            
                            # Manage CE data buffer
                            if len(ce_data) >= max(lookback, sarimax_lookback):
                                ce_data.pop(0)
                            ce_data.append(ce_price)
                            
                    except (KeyError, TypeError, ValueError):
                        pass
                
                # Process PE data
                pe_feed = data['feeds'].get(INSTRUMENT_TOKEN_PE, {})
                if pe_feed and 'fullFeed' in pe_feed:
                    try:
                        pe_ltp = pe_feed.get('fullFeed', {}).get('marketFF', {}).get('ltpc', {}).get('ltp')
                        if pe_ltp is not None:
                            pe_price = float(pe_ltp)
                            pe_tick_count += 1
                            
                            # Manage PE data buffer
                            if len(pe_data) >= max(lookback, sarimax_lookback):
                                pe_data.pop(0)
                            pe_data.append(pe_price)
                            
                    except (KeyError, TypeError, ValueError):
                        pass
            
            tick_count += 1
            
            # Use CE price as primary for predictions
            if ce_price > 0:
                last_price = ce_price
                
                # Update live_data with CE prices for prediction model
                if len(live_data) >= max(lookback, sarimax_lookback):
                    live_data.pop(0)
                live_data.append(ce_price)
            
            # Update status
            stats = trading_bot.get_performance_stats()
            mode_indicator = "LIVE" if not trading_bot.use_paper_trading else "PAPER"
            g_current_status = (
                f"CE: {ce_price:.2f} ({ce_tick_count}) | "
                f"PE: {pe_price:.2f} ({pe_tick_count}) | "
                f"Balance: {trading_bot.balance:.2f} ({stats['return_percentage']:+.1f}%) | "
                f"Position: {trading_bot.position or 'None'} | "
                f"Trades: {stats['total_trades']} | "
                f"WinRate: {stats['win_rate']:.1f}% | "
                f"Order: {order_status} | "
                f"ENSEMBLE (L+C+S) | Target: 2% | SL: 1% | "
                f"{mode_indicator} | "
                f"Time: {datetime.datetime.now().strftime('%H:%M:%S')}"
            )
            
            # Make predictions if we have enough data
            min_data_required = max(lookback, sarimax_lookback)
            if len(live_data) >= min_data_required and ce_price > 0 and pe_price > 0:
                predict_with_ensemble(live_data, ce_price, pe_price)
            else:
                g_current_status += f" | Data: {len(live_data)}/{min_data_required}"
            
            # Print status every 30 ticks to avoid spam
            if tick_count % 30 == 0:
                sys.stdout.write(f"\r{g_current_status}")
                sys.stdout.flush()
                
        except Exception as e:
            error_msg = f"Error in message processing: {str(e)}"
            print(f"\n{error_msg}")
            g_current_status = error_msg
            traceback.print_exc()

    try:
        configuration = get_upstox_config()
        websocket_api = upstox_client.WebsocketApi(upstox_client.ApiClient(configuration))
        auth_response = websocket_api.get_portfolio_stream_feed_authorize("2.0")
        
        if not auth_response.data or not auth_response.data.authorized_redirect_uri:
            raise Exception("Failed to authorize WebSocket connection")
        
        # Subscribe to both instruments
        streamer = upstox_client.MarketDataStreamerV3(
            upstox_client.ApiClient(configuration),
            [INSTRUMENT_TOKEN_CE, INSTRUMENT_TOKEN_PE],  # Both instruments
            "full"
        )
        
        streamer.on("message", on_message)
        streamer.on("error", on_error)
        
        print("Connecting to WebSocket for both CE and PE instruments...")
        g_current_status = "Connecting to dual instrument WebSocket with ENSEMBLE models..."
        streamer.connect()
        
    except Exception as e:
        error_msg = f"Failed to establish WebSocket connection: {e}"
        print(error_msg)
        g_current_status = error_msg
        traceback.print_exc()

# Flask API Routes
@app.route('/update', methods=['POST'])
@cross_origin()
def update():
    """Update models or parameters"""
    global lstm_mae, cnn_accuracy, sarimax_mae, g_current_status
    try:
        data = request.get_json()
        if 'Updated' in data:
            if data['Updated'] in ['LSTM', 'CNN', 'SARIMAX', 'both', 'all']:
                models_loaded = load_all_models()
                g_current_status = f"Models updated: {data['Updated']} - Loaded: {models_loaded}"
            return jsonify({'message': 'Update received successfully'}), 200
        
        if 'LSTM' in data:
            lstm_mae = float(data['LSTM'])
            print(f"LSTM MAE updated to: {lstm_mae}")
        if 'CNN' in data:
            cnn_accuracy = float(data['CNN'])
            print(f"CNN accuracy updated to: {cnn_accuracy}")
        if 'SARIMAX' in data:
            sarimax_mae = float(data['SARIMAX'])
            print(f"SARIMAX MAE updated to: {sarimax_mae}")
            
        g_current_status = f"Model metrics updated - LSTM MAE: {lstm_mae}, CNN Acc: {cnn_accuracy}, SARIMAX MAE: {sarimax_mae}"
        return jsonify({'message': 'Model metrics updated successfully'}), 200
        
    except Exception as e:
        error_msg = f"Error in update endpoint: {str(e)}"
        print(error_msg)
        g_current_status = error_msg
        return jsonify({'error': error_msg}), 500

@app.route('/trade_logs', methods=['GET'])
@cross_origin()
def serve_trade_logs():
    """Get comprehensive trading logs and statistics"""
    try:
        # Get recent logs
        recent_logs = trade_log_global[-50:] if trade_log_global else []
        
        # Get recent trades with proper serialization
        recent_trades_serialized = []
        for trade in recent_trades[-20:]:
            trade_copy = trade.copy()
            if 'time' in trade_copy and hasattr(trade_copy['time'], 'isoformat'):
                trade_copy['time'] = trade_copy['time'].isoformat()
            recent_trades_serialized.append(trade_copy)
        
        stats = trading_bot.get_performance_stats()
        
        # Fetch live balance if not using paper trading
        current_balance = trading_bot.balance
        if not trading_bot.use_paper_trading:
            live_balance = get_upstox_funds()
            if live_balance is not None:
                current_balance = live_balance
        
        # Convert numpy float32 values to native Python floats for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        # Convert model predictions to JSON-serializable format
        serializable_model_predictions = {}
        for model_name, prediction_data in model_predictions.items():
            serializable_model_predictions[model_name] = {
                'signal': int(prediction_data['signal']),
                'confidence': float(prediction_data['confidence']),
                'prediction': float(prediction_data.get('prediction', 0)),
                'class_prob': float(prediction_data.get('class_prob', 0))
            }
        
        response_data = {
            'current_status': g_current_status,
            'global_logs': recent_logs,
            'recent_trades': recent_trades_serialized,
            'performance_stats': convert_numpy_types(stats),
            'balance': float(current_balance),
            'last_price': float(last_price) if last_price is not None else 0,
            'ce_price': float(ce_price) if ce_price else 0,
            'pe_price': float(pe_price) if pe_price else 0,
            'current_position': trading_bot.position,
            'entry_price': float(trading_bot.entry_price) if trading_bot.entry_price else 0,
            'shares': trading_bot.shares,
            'target': float(trading_bot.target) if trading_bot.target else 0,
            'stop_loss': float(trading_bot.stop_loss) if trading_bot.stop_loss else 0,
            'last_prediction_time': last_prediction_time.isoformat() if last_prediction_time else None,
            'last_signal': int(last_signal),
            'model_metrics': {
                'lstm_mae': float(lstm_mae),
                'cnn_accuracy': float(cnn_accuracy),
                'sarimax_mae': float(sarimax_mae)
            },
            'model_predictions': serializable_model_predictions,
            'predicted_next_close': float(predicted_next_close) if predicted_next_close else 0,
            'server_time': datetime.datetime.now().isoformat(),
            'trading_mode': 'LIVE' if not trading_bot.use_paper_trading else 'PAPER',
            'current_instrument': trading_bot.current_instrument,
            'data_points': len(live_data),
            'required_data_points': max(lookback, sarimax_lookback),
            'target_percentage': 2.0,
            'stop_loss_percentage': 1.0,
            'model_type': 'ENSEMBLE (LSTM+CNN+SARIMAX)',
            'order_status': order_status
        }
        
        return jsonify(response_data), 200
        
    except Exception as e:
        error_msg = f"Error in trade_logs endpoint: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        return jsonify({
            'error': error_msg,
            'current_status': g_current_status,
            'global_logs': [],
            'balance': 0,
            'last_price': 0,
            'ce_price': 0,
            'pe_price': 0,
            'model_type': 'ENSEMBLE',
            'order_status': order_status
        }), 500

@app.route('/status', methods=['GET'])
@cross_origin()
def get_status():
    """Simple endpoint to get current status"""
    try:
        stats = trading_bot.get_performance_stats()
        
        # Fetch live balance if not using paper trading
        current_balance = trading_bot.balance
        if not trading_bot.use_paper_trading:
            live_balance = get_upstox_funds()
            if live_balance is not None:
                current_balance = live_balance
                
        return jsonify({
            'status': g_current_status,
            'timestamp': datetime.datetime.now().isoformat(),
            'last_price': float(last_price) if last_price is not None else 0,
            'ce_price': float(ce_price) if ce_price else 0,
            'pe_price': float(pe_price) if pe_price else 0,
            'balance': float(current_balance),
            'performance_stats': stats,
            'trading_mode': 'LIVE' if not trading_bot.use_paper_trading else 'PAPER',
            'current_position': trading_bot.position,
            'current_instrument': trading_bot.current_instrument,
            'target_percentage': 2.0,
            'stop_loss_percentage': 1.0,
            'model_type': 'ENSEMBLE (LSTM+CNN+SARIMAX)',
            'models_loaded': {
                'lstm': lstm_model is not None,
                'cnn': cnn_model is not None,
                'sarimax': sarimax_model is not None
            },
            'order_status': order_status
        }), 200
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'Error getting status',
            'model_type': 'ENSEMBLE',
            'order_status': order_status
        }), 500

@app.route('/model_predictions', methods=['GET'])
@cross_origin()
def get_model_predictions():
    """Get detailed predictions from all three models"""
    try:
        return jsonify({
            'model_predictions': model_predictions,
            'timestamp': datetime.datetime.now().isoformat(),
            'models_loaded': {
                'lstm': lstm_model is not None,
                'cnn': cnn_model is not None,
                'sarimax': sarimax_model is not None
            },
            'model_metrics': {
                'lstm_mae': lstm_mae,
                'cnn_accuracy': cnn_accuracy,
                'sarimax_mae': sarimax_mae
            },
            'data_points': len(live_data),
            'lookback_lstm_cnn': lookback,
            'lookback_sarimax': sarimax_lookback,
            'order_status': order_status
        }), 200
    except Exception as e:
        return jsonify({
            'error': str(e),
            'model_predictions': {},
            'order_status': order_status
        }), 500

@app.route('/toggle_trading_mode', methods=['POST'])
@cross_origin()
def toggle_trading_mode():
    """Toggle between paper and live trading"""
    try:
        data = request.get_json()
        if 'mode' in data:
            if data['mode'] in ['paper', 'live']:
                trading_bot.use_paper_trading = (data['mode'] == 'paper')
                mode_msg = f"Trading mode set to: {data['mode']}"
                print(mode_msg)
                return jsonify({'message': mode_msg}), 200
            else:
                return jsonify({'error': 'Invalid mode. Use "paper" or "live"'}), 400
        else:
            # Toggle current mode
            trading_bot.use_paper_trading = not trading_bot.use_paper_trading
            current_mode = 'paper' if trading_bot.use_paper_trading else 'live'
            mode_msg = f"Trading mode toggled to: {current_mode}"
            print(mode_msg)
            return jsonify({'message': mode_msg, 'mode': current_mode}), 200
            
    except Exception as e:
        error_msg = f"Error in toggle_trading_mode endpoint: {str(e)}"
        print(error_msg)
        return jsonify({'error': error_msg}), 500

# Initialize trading bot
trading_bot = TradingBot(balance=100000)

# Main execution
if __name__ == '__main__':
    import os
    
    print("="*80)
    print("ENHANCED ENSEMBLE TRADING BOT - CNN+LSTM+SARIMAX WITH ORDER TRACKING")
    print("="*80)
    
    # Check trading mode
    trading_mode = "PAPER TRADING" if trading_bot.use_paper_trading else "LIVE TRADING"
    print(f"🎯 Trading Mode: {trading_mode}")
    
    if not trading_bot.use_paper_trading:
        # Fetch initial live balance
        live_balance = get_upstox_funds()
        if live_balance is not None:
            trading_bot.balance = live_balance
            print(f"💰 Live Balance: Rs{live_balance:.2f}")
        else:
            print("⚠️ Warning: Could not fetch live balance, using default")
    else:
        print(f"💵 Paper Trading Balance: Rs{trading_bot.balance:,.2f}")
    
    print("🤖 ML Models: LSTM + CNN + SARIMAX Ensemble with Weighted Voting")
    print("🎯 TARGET: 2% profit target")
    print("🛑 STOP-LOSS: 1% stop-loss")
    print("⚖️ ENSEMBLE: Weighted confidence-based signal generation")
    print("📊 ORDER TRACKING: Real-time order status monitoring")
    
    # Instruments info
    print(f"📈 CE Instrument: {INSTRUMENT_TOKEN_CE}")
    print(f"📉 PE Instrument: {INSTRUMENT_TOKEN_PE}")
    
    print(f"🎲 Investment per trade: Rs{trading_bot.investment_per_trade:,.2f}")
    
    # Load all models
    print("\n🤖 Loading all ML models (LSTM + CNN + SARIMAX)...")
    models_loaded = load_all_models()
    
    print(f"✅ Models loaded: {models_loaded}")
    if not any(models_loaded.values()):
        print("⚠️ Warning: No models loaded successfully. Please ensure model files exist:")
        print("  - lstm_model_upstox_optimized.h5")
        print("  - cnn_model_upstox_optimized.h5")
        print("  - sarimax_model_upstox_optimized.h5")
        print("  - exog_features.pkl")
    
    # Fetch and preprocess data
    print("📊 Fetching historical data...")
    historical_data = fetch_and_preprocess_data()
    if historical_data is None:
        print("❌ Error: Failed to fetch or preprocess data. Exiting...")
        sys.exit(1)

    print(f"✅ Fetched {len(historical_data)} data points")

    # Initialize live data with larger buffer for SARIMAX
    buffer_size = max(lookback, sarimax_lookback)
    live_data = historical_data['Close'].tolist()[-buffer_size:]
    print(f"✅ Initialized with {len(live_data)} price points (buffer: {buffer_size})")

    # Set initial status
    mode_indicator = "LIVE" if not trading_bot.use_paper_trading else "PAPER"
    g_current_status = f"Enhanced ensemble trading bot (LSTM+CNN+SARIMAX) with order tracking initialized for {mode_indicator} dual instrument trading with 2% target and 1% SL, starting services..."
    print(g_current_status)

    # Start Flask server in a separate thread
    print("\n🌐 Starting Flask server on port 5000...")
    flask_thread = threading.Thread(
        target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False),
        daemon=True
    )
    flask_thread.start()
    
    # Start order updates WebSocket in a separate thread (only for live trading)
    if not trading_bot.use_paper_trading:
        print("📡 Starting order updates WebSocket...")
        order_thread = threading.Thread(target=run_order_updates, daemon=True)
        order_thread.start()
    else:
        print("📝 Paper trading mode - skipping order updates WebSocket")
    
    # Give services time to start
    time.sleep(3)
    print("✅ All services started successfully")
    
    # Print available endpoints
    print("\n📡 Available API Endpoints:")
    print("  GET  /status              - Get current bot status")
    print("  GET  /trade_logs          - Get trading logs and performance")
    print("  GET  /model_predictions   - Get individual model predictions")
    print("  POST /update              - Update models or parameters")
    print("  POST /toggle_trading_mode - Switch between paper and live trading")
    
    # Start main WebSocket
    now = datetime.datetime.now()
    print(f"\n🚀 Starting ENHANCED ENSEMBLE WebSocket at: {now.strftime('%Y-%m-%d %H:%M:%S')}")
    print("🔄 Enhanced Strategy: Weighted confidence voting from all three models with order tracking")
    g_current_status = f"Starting ENHANCED ENSEMBLE dual instrument {mode_indicator} trading WebSocket with order tracking at {now.strftime('%H:%M:%S')}..."
    
    try:
        start_websocket()
    except KeyboardInterrupt:
        print(f"\n\n🛑 Shutting down ENHANCED ENSEMBLE {mode_indicator} trading bot...")
        stats = trading_bot.get_performance_stats()
        
        print("\n" + "="*60)
        print(f"📈 FINAL ENHANCED ENSEMBLE {mode_indicator} PERFORMANCE SUMMARY")
        print("="*60)
        print(f"💰 Initial Balance:    Rs{stats['initial_balance']:,.2f}")
        print(f"💰 Final Balance:      Rs{stats['current_balance']:,.2f}")
        print(f"📊 Total Return:       Rs{stats['total_return']:,.2f} ({stats['return_percentage']:+.2f}%)")
        print(f"🎯 Total Trades:       {stats['total_trades']}")
        print(f"✅ Winning Trades:     {stats['winning_trades']}")
        print(f"❌ Losing Trades:      {stats['losing_trades']}")
        print(f"📈 Win Rate:           {stats['win_rate']:.1f}%")
        print(f"💸 Total Fees Paid:    Rs{stats['total_fees_paid']:.2f}")
        print(f"🏆 Largest Win:        Rs{stats['largest_win']:.2f}")
        print(f"💥 Largest Loss:       Rs{stats['largest_loss']:.2f}")
        print(f"🤖 Models Used:        LSTM + CNN + SARIMAX Ensemble")
        print(f"🎯 Target Used:        2% profit")
        print(f"🛑 Stop-Loss Used:     1% loss")
        print(f"📊 Order Tracking:     Enabled")
        print(f"🎮 Trading Mode:       {mode_indicator}")
        print("="*60)
        
        g_current_status = f"ENHANCED ENSEMBLE {mode_indicator} trading bot shutting down..."
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        g_current_status = f"Fatal error: {e}"
        traceback.print_exc()
    
    print(f"\n👋 ENHANCED ENSEMBLE {mode_indicator} trading bot with order tracking stopped. Thank you!")

