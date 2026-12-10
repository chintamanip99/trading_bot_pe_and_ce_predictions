import React, { useState, useEffect, useRef } from 'react';
import './TradingDashboard.css';

const TradingDashboard = () => {
  const [dashboardData, setDashboardData] = useState({
    current_status: 'Loading...',
    ce_price: 0,
    pe_price: 0,
    balance: 0,
    performance_stats: {},
    current_position: null,
    entry_price: 0,
    shares: 0,
    target: 0,
    stop_loss: 0,
    model_predictions: {},
    global_logs: [],
    recent_trades: [],
    order_status: 'complete',
    trading_mode: 'PAPER',
    current_instrument: null,
    last_signal: 0,
    last_prediction_time: null,
    model_metrics: {},
    predicted_next_close: 0,
    server_time: null,
    model_type: 'LOOSENED CONSENSUS (LSTM+CNN+SARIMAX)',
    data_points: 0,
    required_data_points: 0,
    last_price: 0
  });
  
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState('');
  const intervalRef = useRef();

  // Fetch data from Flask API - Updated to match your endpoints
  const fetchDashboardData = async () => {
    try {
      const response = await fetch('http://localhost:5000/trade_logs');
      if (!response.ok) throw new Error('Failed to fetch dashboard data');
      
      const data = await response.json();
      
      // Transform the data to match our component structure
      const transformedData = {
        current_status: data.current_status || 'No status',
        ce_price: data.ce_price || 0,
        pe_price: data.pe_price || 0,
        balance: data.balance || 0,
        performance_stats: data.performance_stats || {},
        current_position: data.current_position,
        entry_price: data.entry_price || 0,
        shares: data.shares || 0,
        target: data.target || 0,
        stop_loss: data.stop_loss || 0,
        model_predictions: data.model_predictions || {},
        global_logs: data.global_logs || [],
        recent_trades: data.recent_trades || [],
        order_status: data.order_status || 'complete',
        trading_mode: data.trading_mode || 'PAPER',
        current_instrument: data.current_instrument,
        last_signal: data.last_signal || 0,
        last_prediction_time: data.last_prediction_time,
        model_metrics: data.model_metrics || {},
        predicted_next_close: data.predicted_next_close || 0,
        server_time: data.server_time,
        model_type: data.model_type || 'LOOSENED CONSENSUS (LSTM+CNN+SARIMAX)',
        data_points: data.data_points || 0,
        required_data_points: data.required_data_points || 0,
        last_price: data.last_price || 0
      };
      
      setDashboardData(transformedData);
      setError('');
    } catch (err) {
      setError('Connection error: ' + err.message);
      console.error('Fetch error:', err);
    } finally {
      setIsLoading(false);
    }
  };

  // Toggle trading mode - Updated endpoint
  const toggleTradingMode = async () => {
    try {
      const response = await fetch('http://localhost:5000/toggle_trading_mode', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        }
      });
      
      if (response.ok) {
        const result = await response.json();
        fetchDashboardData(); // Refresh data
        alert(result.message || 'Trading mode toggled');
      }
    } catch (err) {
      setError('Failed to toggle trading mode: ' + err.message);
    }
  };

  // Update model endpoint - Your Python code has this endpoint
  const updateModel = async (modelType) => {
    try {
      const response = await fetch('http://localhost:5000/update', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ Updated: modelType })
      });
      
      if (response.ok) {
        const result = await response.json();
        fetchDashboardData();
        alert(`Model updated: ${modelType}`);
      }
    } catch (err) {
      setError('Failed to update model: ' + err.message);
    }
  };

  // Reset position - Updated endpoint
  const resetPosition = async () => {
    try {
      const response = await fetch('http://localhost:5000/reset_position', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        }
      });
      
      if (response.ok) {
        const result = await response.json();
        fetchDashboardData();
        alert('Position reset successfully');
      }
    } catch (err) {
      setError('Failed to reset position: ' + err.message);
    }
  };

  // Get current status only
  const fetchStatus = async () => {
    try {
      const response = await fetch('http://localhost:5000/status');
      if (response.ok) {
        const data = await response.json();
        setDashboardData(prev => ({
          ...prev,
          current_status: data.status || prev.current_status,
          ce_price: data.ce_price || prev.ce_price,
          pe_price: data.pe_price || prev.pe_price,
          balance: data.balance || prev.balance,
          trading_mode: data.trading_mode || prev.trading_mode,
          current_position: data.current_position,
          order_status: data.order_status || prev.order_status
        }));
      }
    } catch (err) {
      console.error('Status fetch error:', err);
    }
  };

  useEffect(() => {
    // Initial data load
    fetchDashboardData();
    
    // Set up polling intervals
    intervalRef.current = setInterval(fetchDashboardData, 5000); // Full data every 5 seconds
    const statusInterval = setInterval(fetchStatus, 1000); // Status updates every second

    return () => {
      clearInterval(intervalRef.current);
      clearInterval(statusInterval);
    };
  }, []);

  // Helper functions
  const getSignalColor = (signal) => {
    switch(signal) {
      case 1: return 'signal-bullish';
      case 2: return 'signal-bearish';
      default: return 'signal-neutral';
    }
  };

  const getSignalText = (signal) => {
    switch(signal) {
      case 1: return 'BUY CE';
      case 2: return 'BUY PE';
      default: return 'HOLD';
    }
  };

  const getPositionColor = (position) => {
    return position ? 'position-active' : 'position-inactive';
  };

  const formatCurrency = (amount) => {
    if (amount === null || amount === undefined) return '₹0.00';
    return new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency: 'INR',
      minimumFractionDigits: 2,
      maximumFractionDigits: 2
    }).format(amount);
  };

  const formatDate = (dateString) => {
    if (!dateString) return 'N/A';
    try {
      return new Date(dateString).toLocaleTimeString();
    } catch {
      return dateString;
    }
  };

  // Safe data access
  const performanceStats = dashboardData.performance_stats || {};
  const modelPredictions = dashboardData.model_predictions || {};
  const modelMetrics = dashboardData.model_metrics || {};
  const recentLogs = Array.isArray(dashboardData.global_logs) 
    ? dashboardData.global_logs.slice(-10) 
    : [];

  // Calculate P&L if we have a position
  const calculateCurrentPnl = () => {
    if (!dashboardData.current_position || !dashboardData.entry_price || !dashboardData.shares) return 0;
    
    const currentPrice = dashboardData.current_position === 'CE' 
      ? dashboardData.ce_price 
      : dashboardData.pe_price;
    
    if (!currentPrice) return 0;
    
    return (currentPrice - dashboardData.entry_price) * dashboardData.shares;
  };

  if (isLoading) {
    return (
      <div className="dashboard-loading">
        <div className="loading-spinner"></div>
        <p>Loading Loosened Consensus Trading Dashboard...</p>
      </div>
    );
  }

  return (
    <div className="trading-dashboard">
      {/* Header */}
      <header className="dashboard-header">
        <div className="header-main">
          <h1>🤖 Ensemble Trading Bot - {dashboardData.model_type}</h1>
          <div className="header-controls">
            <button 
              className={`mode-toggle ${dashboardData.trading_mode === 'LIVE' ? 'live-mode' : 'paper-mode'}`}
              onClick={toggleTradingMode}
            >
              {dashboardData.trading_mode} TRADING
            </button>
            <button className="reset-btn" onClick={resetPosition}>
              🗑️ Reset Position
            </button>
            <div className="model-update-controls">
              <button className="model-btn" onClick={() => updateModel('LSTM')}>
                🔄 Update LSTM
              </button>
              <button className="model-btn" onClick={() => updateModel('CNN')}>
                🔄 Update CNN
              </button>
              <button className="model-btn" onClick={() => updateModel('SARIMAX')}>
                🔄 Update SARIMAX
              </button>
            </div>
          </div>
        </div>
        <div className="header-subtitle">
          Loosened Consensus • 2+ models agree • Individual Confidence: 0.45 • Ensemble: 0.50
        </div>
      </header>

      {error && (
        <div className="error-banner">
          ⚠️ {error}
        </div>
      )}

      {/* Main Status Bar */}
      <div className="status-bar">
        <div className="status-content">
          <span className="status-text">{dashboardData.current_status}</span>
          <span className={`order-status ${dashboardData.order_status}`}>
            Order: {dashboardData.order_status?.toUpperCase()}
          </span>
        </div>
      </div>

      {/* Key Metrics Grid */}
      <div className="metrics-grid">
        {/* CE Option Card */}
        <div className="metric-card price-card">
          <div className="card-header">
            <h3>📈 CE Option (Bullish)</h3>
            <span className="price-value">{dashboardData.ce_price?.toFixed(2) || '0.00'}</span>
          </div>
          <div className="card-body">
            <div className="price-info">
              Last Price: {dashboardData.last_price?.toFixed(2) || '0.00'}
            </div>
          </div>
        </div>

        {/* PE Option Card */}
        <div className="metric-card price-card">
          <div className="card-header">
            <h3>📉 PE Option (Bearish)</h3>
            <span className="price-value">{dashboardData.pe_price?.toFixed(2) || '0.00'}</span>
          </div>
          <div className="card-body">
            <div className="price-info">
              Instrument: {dashboardData.current_instrument || 'None'}
            </div>
          </div>
        </div>

        {/* Balance Card */}
        <div className="metric-card balance-card">
          <div className="card-header">
            <h3>💰 Balance</h3>
            <span className="balance-value">{formatCurrency(dashboardData.balance)}</span>
          </div>
          <div className="card-body">
            <div className="return-indicator">
              <span className={`return-value ${(performanceStats.return_percentage || 0) >= 0 ? 'positive' : 'negative'}`}>
                {(performanceStats.return_percentage || 0).toFixed(2)}%
              </span>
              <div className="balance-change">
                {formatCurrency(performanceStats.total_return)} total return
              </div>
            </div>
          </div>
        </div>

        {/* Position Card */}
        <div className="metric-card position-card">
          <div className="card-header">
            <h3>🎯 Current Position</h3>
            <span className={`position-value ${getPositionColor(dashboardData.current_position)}`}>
              {dashboardData.current_position || 'FLAT'}
            </span>
          </div>
          {dashboardData.current_position && (
            <div className="card-body">
              <div className="position-details">
                <div>Entry: {dashboardData.entry_price?.toFixed(2)}</div>
                <div>Shares: {dashboardData.shares}</div>
                <div>Target: {dashboardData.target?.toFixed(2)}</div>
                <div>Stop Loss: {dashboardData.stop_loss?.toFixed(2)}</div>
                <div className={`pnl ${calculateCurrentPnl() >= 0 ? 'positive' : 'negative'}`}>
                  P&L: {formatCurrency(calculateCurrentPnl())}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Model Predictions */}
      <div className="predictions-section">
        <h2>🤖 Model Predictions - {dashboardData.model_type}</h2>
        <div className="models-grid">
          {/* LSTM Model */}
          <div className="model-card">
            <div className="model-header">
              <h4>🧠 LSTM</h4>
              <span className={`signal-indicator ${getSignalColor(modelPredictions.lstm?.signal)}`}>
                {getSignalText(modelPredictions.lstm?.signal)}
              </span>
            </div>
            <div className="model-confidence">
              Confidence: {(modelPredictions.lstm?.confidence * 100 || 0).toFixed(1)}%
            </div>
            <div className="model-prediction">
              Pred: {modelPredictions.lstm?.prediction?.toFixed(2) || '0.00'}
            </div>
            <div className="model-metric">
              MAE: {modelMetrics.lstm_mae?.toFixed(4) || 'N/A'}
            </div>
          </div>

          {/* CNN Model */}
          <div className="model-card">
            <div className="model-header">
              <h4>🖼️ CNN</h4>
              <span className={`signal-indicator ${getSignalColor(modelPredictions.cnn?.signal)}`}>
                {getSignalText(modelPredictions.cnn?.signal)}
              </span>
            </div>
            <div className="model-confidence">
              Confidence: {(modelPredictions.cnn?.confidence * 100 || 0).toFixed(1)}%
            </div>
            <div className="model-prediction">
              Class Prob: {(modelPredictions.cnn?.class_prob * 100 || 0).toFixed(1)}%
            </div>
            <div className="model-metric">
              Accuracy: {modelMetrics.cnn_accuracy?.toFixed(4) || 'N/A'}
            </div>
          </div>

          {/* SARIMAX Model */}
          <div className="model-card">
            <div className="model-header">
              <h4>📊 SARIMAX</h4>
              <span className={`signal-indicator ${getSignalColor(modelPredictions.sarimax?.signal)}`}>
                {getSignalText(modelPredictions.sarimax?.signal)}
              </span>
            </div>
            <div className="model-confidence">
              Confidence: {(modelPredictions.sarimax?.confidence * 100 || 0).toFixed(1)}%
            </div>
            <div className="model-prediction">
              Pred: {modelPredictions.sarimax?.prediction?.toFixed(2) || '0.00'}
            </div>
            <div className="model-metric">
              MAE: {modelMetrics.sarimax_mae?.toFixed(4) || 'N/A'}
            </div>
          </div>

          {/* Ensemble Summary */}
          <div className="model-card ensemble-card">
            <div className="model-header">
              <h4>⚡ ENSEMBLE SUMMARY</h4>
              <span className={`signal-indicator ${getSignalColor(dashboardData.last_signal)}`}>
                {getSignalText(dashboardData.last_signal)}
              </span>
            </div>
            <div className="ensemble-info">
              <div>Type: <strong>{dashboardData.model_type}</strong></div>
              <div>Last Prediction: {formatDate(dashboardData.last_prediction_time)}</div>
              <div>Next Close Pred: {dashboardData.predicted_next_close?.toFixed(2) || '0.00'}</div>
              <div>Data: {dashboardData.data_points}/{dashboardData.required_data_points}</div>
            </div>
          </div>
        </div>
      </div>

      {/* Performance Statistics */}
      <div className="performance-section">
        <h2>📊 Performance Statistics</h2>
        <div className="stats-grid">
          <div className="stat-item">
            <span className="stat-label">Total Trades</span>
            <span className="stat-value">{performanceStats.total_trades || 0}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Winning Trades</span>
            <span className="stat-value positive">{performanceStats.winning_trades || 0}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Losing Trades</span>
            <span className="stat-value negative">{performanceStats.losing_trades || 0}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Win Rate</span>
            <span className="stat-value">{(performanceStats.win_rate || 0).toFixed(1)}%</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Total Return</span>
            <span className={`stat-value ${(performanceStats.total_return || 0) >= 0 ? 'positive' : 'negative'}`}>
              {formatCurrency(performanceStats.total_return)}
            </span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Largest Win</span>
            <span className="stat-value positive">{formatCurrency(performanceStats.largest_win)}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Largest Loss</span>
            <span className="stat-value negative">{formatCurrency(performanceStats.largest_loss)}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Total Fees</span>
            <span className="stat-value">{formatCurrency(performanceStats.total_fees_paid)}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Initial Balance</span>
            <span className="stat-value">{formatCurrency(performanceStats.initial_balance)}</span>
          </div>
        </div>
      </div>

      {/* Recent Trade Logs */}
      <div className="logs-section">
        <h2>📋 Recent Trade Activity</h2>
        <div className="logs-container">
          {recentLogs.length > 0 ? (
            recentLogs.map((log, index) => (
              <div key={index} className={`log-entry ${log.message?.includes('EXIT') ? 
                log.message?.includes('STOP LOSS') ? 'log-loss' : 'log-profit' : 
                log.message?.includes('ENTRY') ? 'log-entry' : 'log-info'}`}>
                <span className="log-time">
                  {formatDate(log.timestamp)}
                </span>
                <span className="log-message">{log.message || 'No message'}</span>
              </div>
            ))
          ) : (
            <div className="no-logs">No trade logs available</div>
          )}
        </div>
      </div>

      {/* System Info */}
      <div className="system-info">
        <h3>⚙️ System Information</h3>
        <div className="system-grid">
          <div className="system-item">
            <span className="system-label">Model Type:</span>
            <span className="system-value">{dashboardData.model_type}</span>
          </div>
          <div className="system-item">
            <span className="system-label">Consensus Type:</span>
            <span className="system-value">Loosened (2+ models agree)</span>
          </div>
          <div className="system-item">
            <span className="system-label">Individual Model Threshold:</span>
            <span className="system-value">0.45 confidence</span>
          </div>
          <div className="system-item">
            <span className="system-label">Ensemble Threshold:</span>
            <span className="system-value">0.50 confidence</span>
          </div>
          <div className="system-item">
            <span className="system-label">Target:</span>
            <span className="system-value positive">1% profit</span>
          </div>
          <div className="system-item">
            <span className="system-label">Stop Loss:</span>
            <span className="system-value negative">30% loss</span>
          </div>
        </div>
      </div>

      {/* Footer */}
      <footer className="dashboard-footer">
        <div className="footer-info">
          <span>🤖 {dashboardData.model_type} • {dashboardData.trading_mode} Mode</span>
          <span>🎯 Target: 1% • 🛑 Stop-Loss: 30%</span>
          <span>📡 Order Status: {dashboardData.order_status}</span>
          <span>🕒 Server Time: {formatDate(dashboardData.server_time)}</span>
        </div>
        <div className="last-update">
          Last update: {new Date().toLocaleTimeString()}
        </div>
      </footer>
    </div>
  );
};

export default TradingDashboard;