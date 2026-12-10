// import React, { useState, useEffect, useRef } from 'react';
// import './TradingDashboard.css';

// const TradingDashboard = () => {
//   const [dashboardData, setDashboardData] = useState({
//     current_status: '',
//     ce_price: 0,
//     pe_price: 0,
//     balance: 0,
//     performance_stats: {},
//     current_position: null,
//     model_predictions: {},
//     global_logs: [], // Changed from trade_logs to global_logs
//     order_status: 'complete',
//     trading_mode: 'PAPER'
//   });
  
//   const [isLoading, setIsLoading] = useState(true);
//   const [error, setError] = useState('');
//   const intervalRef = useRef();

//   // Fetch data from Flask API
//   const fetchDashboardData = async () => {
//     try {
//       const response = await fetch('http://localhost:5000/trade_logs');
//       if (!response.ok) throw new Error('Failed to fetch data');
      
//       const data = await response.json();
//       setDashboardData(data);
//       setError('');
//     } catch (err) {
//       setError('Connection error: ' + err.message);
//     } finally {
//       setIsLoading(false);
//     }
//   };

//   // Toggle trading mode
//   const toggleTradingMode = async () => {
//     try {
//       const newMode = dashboardData.trading_mode === 'PAPER' ? 'live' : 'paper';
//       const response = await fetch('http://localhost:5000/toggle_trading_mode', {
//         method: 'POST',
//         headers: {
//           'Content-Type': 'application/json',
//         },
//         body: JSON.stringify({ mode: newMode })
//       });
      
//       if (response.ok) {
//         fetchDashboardData(); // Refresh data
//       }
//     } catch (err) {
//       setError('Failed to toggle trading mode');
//     }
//   };

//   // Update models
//   const updateModels = async () => {
//     try {
//       const response = await fetch('http://localhost:5000/update', {
//         method: 'POST',
//         headers: {
//           'Content-Type': 'application/json',
//         },
//         body: JSON.stringify({ Updated: 'all' })
//       });
      
//       if (response.ok) {
//         alert('Models updated successfully');
//       }
//     } catch (err) {
//       setError('Failed to update models');
//     }
//   };

//   useEffect(() => {
//     fetchDashboardData();
//     intervalRef.current = setInterval(fetchDashboardData, 2000); // Update every 2 seconds

//     return () => clearInterval(intervalRef.current);
//   }, []);

//   // Helper functions
//   const getSignalColor = (signal) => {
//     switch(signal) {
//       case 1: return 'signal-bullish';
//       case -1: return 'signal-bearish';
//       default: return 'signal-neutral';
//     }
//   };

//   const getSignalText = (signal) => {
//     switch(signal) {
//       case 1: return 'BULLISH';
//       case -1: return 'BEARISH';
//       default: return 'NEUTRAL';
//     }
//   };

//   const getPositionColor = (position) => {
//     return position ? 'position-active' : 'position-inactive';
//   };

//   const formatCurrency = (amount) => {
//     return new Intl.NumberFormat('en-IN', {
//       style: 'currency',
//       currency: 'INR',
//       minimumFractionDigits: 2
//     }).format(amount);
//   };

//   if (isLoading) {
//     return (
//       <div className="dashboard-loading">
//         <div className="loading-spinner"></div>
//         <p>Loading Ensemble Trading Dashboard...</p>
//       </div>
//     );
//   }

//   return (
//     <div className="trading-dashboard">
//       {/* Header */}
//       <header className="dashboard-header">
//         <div className="header-main">
//           <h1>🤖 Ensemble Trading Bot</h1>
//           <div className="header-controls">
//             <button 
//               className={`mode-toggle ${dashboardData.trading_mode === 'LIVE' ? 'live-mode' : 'paper-mode'}`}
//               onClick={toggleTradingMode}
//             >
//               {dashboardData.trading_mode} TRADING
//             </button>
//             <button className="update-btn" onClick={updateModels}>
//               🔄 Update Models
//             </button>
//           </div>
//         </div>
//         <div className="header-subtitle">
//           LSTM + CNN + SARIMAX Ensemble • 2% Target • 1% Stop-Loss
//         </div>
//       </header>

//       {error && (
//         <div className="error-banner">
//           ⚠️ {error}
//         </div>
//       )}

//       {/* Main Status Bar */}
//       <div className="status-bar">
//         <div className="status-content">
//           <span className="status-text">{dashboardData.current_status}</span>
//           <span className={`order-status ${dashboardData.order_status}`}>
//             Order: {dashboardData.order_status?.toUpperCase()}
//           </span>
//         </div>
//       </div>

//       {/* Key Metrics Grid */}
//       <div className="metrics-grid">
//         {/* Price Cards */}
//         <div className="metric-card price-card">
//           <div className="card-header">
//             <h3>📈 CE Option</h3>
//             <span className="price-value">{dashboardData.ce_price?.toFixed(2)}</span>
//           </div>
//         </div>

//         <div className="metric-card price-card">
//           <div className="card-header">
//             <h3>📉 PE Option</h3>
//             <span className="price-value">{dashboardData.pe_price?.toFixed(2)}</span>
//           </div>
//         </div>

//         {/* Balance Card */}
//         <div className="metric-card balance-card">
//           <div className="card-header">
//             <h3>💰 Balance</h3>
//             <span className="balance-value">{formatCurrency(dashboardData.balance)}</span>
//           </div>
//           <div className="return-indicator">
//             <span className={`return-value ${dashboardData.performance_stats?.return_percentage >= 0 ? 'positive' : 'negative'}`}>
//               {dashboardData.performance_stats?.return_percentage?.toFixed(2)}%
//             </span>
//           </div>
//         </div>

//         {/* Position Card */}
//         <div className="metric-card position-card">
//           <div className="card-header">
//             <h3>🎯 Current Position</h3>
//             <span className={`position-value ${getPositionColor(dashboardData.current_position)}`}>
//               {dashboardData.current_position || 'FLAT'}
//             </span>
//           </div>
//           {dashboardData.current_position && (
//             <div className="position-details">
//               <div>Entry: {dashboardData.entry_price?.toFixed(2)}</div>
//               <div>Target: {dashboardData.target?.toFixed(2)}</div>
//               <div>SL: {dashboardData.stop_loss?.toFixed(2)}</div>
//             </div>
//           )}
//         </div>
//       </div>

//       {/* Model Predictions */}
//       <div className="predictions-section">
//         <h2>🤖 Model Predictions</h2>
//         <div className="models-grid">
//           {/* LSTM Model */}
//           <div className="model-card">
//             <div className="model-header">
//               <h4>🧠 LSTM</h4>
//               <span className={`signal-indicator ${getSignalColor(dashboardData.model_predictions?.lstm?.signal)}`}>
//                 {getSignalText(dashboardData.model_predictions?.lstm?.signal)}
//               </span>
//             </div>
//             <div className="model-confidence">
//               Confidence: {((dashboardData.model_predictions?.lstm?.confidence || 0) * 100).toFixed(1)}%
//             </div>
//             <div className="model-prediction">
//               Pred: {(dashboardData.model_predictions?.lstm?.prediction || 0).toFixed(2)}
//             </div>
//           </div>

//           {/* CNN Model */}
//           <div className="model-card">
//             <div className="model-header">
//               <h4>🖼️ CNN</h4>
//               <span className={`signal-indicator ${getSignalColor(dashboardData.model_predictions?.cnn?.signal)}`}>
//                 {getSignalText(dashboardData.model_predictions?.cnn?.signal)}
//               </span>
//             </div>
//             <div className="model-confidence">
//               Confidence: {((dashboardData.model_predictions?.cnn?.confidence || 0) * 100).toFixed(1)}%
//             </div>
//             <div className="model-prediction">
//               Class Prob: {((dashboardData.model_predictions?.cnn?.class_prob || 0) * 100).toFixed(1)}%
//             </div>
//           </div>

//           {/* SARIMAX Model */}
//           <div className="model-card">
//             <div className="model-header">
//               <h4>📊 SARIMAX</h4>
//               <span className={`signal-indicator ${getSignalColor(dashboardData.model_predictions?.sarimax?.signal)}`}>
//                 {getSignalText(dashboardData.model_predictions?.sarimax?.signal)}
//               </span>
//             </div>
//             <div className="model-confidence">
//               Confidence: {((dashboardData.model_predictions?.sarimax?.confidence || 0) * 100).toFixed(1)}%
//             </div>
//             <div className="model-prediction">
//               Pred: {(dashboardData.model_predictions?.sarimax?.prediction || 0).toFixed(2)}
//             </div>
//           </div>

//           {/* Ensemble Summary */}
//           <div className="model-card ensemble-card">
//             <div className="model-header">
//               <h4>⚡ ENSEMBLE</h4>
//               <span className="signal-indicator signal-ensemble">
//                 VOTING SYSTEM
//               </span>
//             </div>
//             <div className="ensemble-votes">
//               <div className="vote-count bullish">
//                 ↑ Bullish: {dashboardData.model_predictions?.bullish_votes || 0}
//               </div>
//               <div className="vote-count bearish">
//                 ↓ Bearish: {dashboardData.model_predictions?.bearish_votes || 0}
//               </div>
//             </div>
//             <div className="final-signal">
//               Final Signal: <strong>{dashboardData.last_signal === 1 ? 'BUY CE' : dashboardData.last_signal === 2 ? 'BUY PE' : 'HOLD'}</strong>
//             </div>
//           </div>
//         </div>
//       </div>

//       {/* Performance Statistics */}
//       <div className="performance-section">
//         <h2>📊 Performance Statistics</h2>
//         <div className="stats-grid">
//           <div className="stat-item">
//             <span className="stat-label">Total Trades</span>
//             <span className="stat-value">{dashboardData.performance_stats?.total_trades || 0}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Winning Trades</span>
//             <span className="stat-value positive">{dashboardData.performance_stats?.winning_trades || 0}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Losing Trades</span>
//             <span className="stat-value negative">{dashboardData.performance_stats?.losing_trades || 0}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Win Rate</span>
//             <span className="stat-value">{dashboardData.performance_stats?.win_rate?.toFixed(1) || 0}%</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Total Return</span>
//             <span className={`stat-value ${(dashboardData.performance_stats?.total_return || 0) >= 0 ? 'positive' : 'negative'}`}>
//               {formatCurrency(dashboardData.performance_stats?.total_return || 0)}
//             </span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Largest Win</span>
//             <span className="stat-value positive">{formatCurrency(dashboardData.performance_stats?.largest_win || 0)}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Largest Loss</span>
//             <span className="stat-value negative">{formatCurrency(dashboardData.performance_stats?.largest_loss || 0)}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Total Fees</span>
//             <span className="stat-value">{formatCurrency(dashboardData.performance_stats?.total_fees_paid || 0)}</span>
//           </div>
//         </div>
//       </div>

//       {/* Recent Trade Logs */}
//       <div className="logs-section">
//         <h2>📋 Recent Trade Logs</h2>
//         <div className="logs-container">
//           {dashboardData.global_logs?.slice(-10).map((log, index) => (
//             <div key={index} className="log-entry">
//               <span className="log-time">
//                 {new Date(log.timestamp).toLocaleTimeString()}
//               </span>
//               <span className="log-message">{log.message}</span>
//             </div>
//           ))}
//           {(!dashboardData.global_logs || dashboardData.global_logs.length === 0) && (
//             <div className="no-logs">No trade logs available</div>
//           )}
//         </div>
//       </div>

//       {/* Footer */}
//       <footer className="dashboard-footer">
//         <div className="footer-info">
//           <span>🤖 Ensemble Trading Bot • LSTM + CNN + SARIMAX</span>
//           <span>🎯 Target: 2% • 🛑 Stop-Loss: 1%</span>
//           <span>📡 Connected: {dashboardData.trading_mode} Mode</span>
//         </div>
//         <div className="last-update">
//           Last update: {new Date().toLocaleTimeString()}
//         </div>
//       </footer>
//     </div>
//   );
// };

// export default TradingDashboard;

import React, { useState, useEffect, useRef } from 'react';
import './TradingDashboard.css';

const TradingDashboard = () => {
  const [dashboardData, setDashboardData] = useState({
    current_status: '',
    ce_price: 0,
    pe_price: 0,
    balance: 0,
    performance_stats: {},
    current_position: null,
    model_predictions: {},
    trade_logs: [], // Changed from global_logs to trade_logs
    order_status: 'complete',
    trading_mode: 'PAPER'
  });
  
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState('');
  const intervalRef = useRef();

  // Fetch data from Flask API
  const fetchDashboardData = async () => {
    try {
      const response = await fetch('http://localhost:5000/trade_logs');
      if (!response.ok) throw new Error('Failed to fetch data');
      
      const data = await response.json();
      
      // Transform the API response to match our expected structure
      const processedData = {
        current_status: data.current_status || 'Monitoring markets...',
        ce_price: data.ce_price || 0,
        pe_price: data.pe_price || 0,
        balance: data.performance?.current_balance || 0,
        performance_stats: {
          current_balance: data.performance?.current_balance || 0,
          initial_balance: data.performance?.initial_balance || 100000,
          total_trades: data.performance?.total_trades || 0,
          winning_trades: data.performance?.winning_trades || 0,
          losing_trades: data.performance?.losing_trades || 0,
          win_rate: data.performance?.win_rate || 0,
          total_return: data.performance?.total_return || 0,
          return_percentage: data.performance?.return_percentage || 0,
          largest_win: data.performance?.largest_win || 0,
          largest_loss: data.performance?.largest_loss || 0,
          total_fees_paid: data.performance?.total_fees_paid || 0
        },
        current_position: data.current_position || null,
        model_predictions: data.model_predictions || {},
        trade_logs: Array.isArray(data.trade_logs) ? data.trade_logs : [],
        order_status: data.order_status || 'complete',
        trading_mode: data.trading_mode || 'PAPER',
        last_signal: data.last_signal || 0
      };
      
      setDashboardData(processedData);
      setError('');
    } catch (err) {
      setError('Connection error: ' + err.message);
      console.error('Fetch error:', err);
    } finally {
      setIsLoading(false);
    }
  };

  // Toggle trading mode
  const toggleTradingMode = async () => {
    try {
      const newMode = dashboardData.trading_mode === 'PAPER' ? 'live' : 'paper';
      const response = await fetch('http://localhost:5000/toggle_trading_mode', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ mode: newMode })
      });
      
      if (response.ok) {
        fetchDashboardData();
      }
    } catch (err) {
      setError('Failed to toggle trading mode');
    }
  };

  // Update models
  const updateModels = async () => {
    try {
      const response = await fetch('http://localhost:5000/update', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ Updated: 'all' })
      });
      
      if (response.ok) {
        alert('Models updated successfully');
        fetchDashboardData();
      }
    } catch (err) {
      setError('Failed to update models');
    }
  };

  // Reset position
  const resetPosition = async () => {
    try {
      const response = await fetch('http://localhost:5000/reset_position', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        }
      });
      
      if (response.ok) {
        alert('Position reset successfully');
        fetchDashboardData();
      }
    } catch (err) {
      setError('Failed to reset position');
    }
  };

  useEffect(() => {
    fetchDashboardData();
    intervalRef.current = setInterval(fetchDashboardData, 2000);

    return () => clearInterval(intervalRef.current);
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
      case 1: return 'BULLISH';
      case 2: return 'BEARISH';
      default: return 'NEUTRAL';
    }
  };

  const getPositionColor = (position) => {
    return position ? 'position-active' : 'position-inactive';
  };

  const formatCurrency = (amount) => {
    if (!amount && amount !== 0) return '₹0.00';
    return new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency: 'INR',
      minimumFractionDigits: 0,
      maximumFractionDigits: 0
    }).format(amount);
  };

  // Safe data access
  const performanceStats = dashboardData.performance_stats || {};
  const modelPredictions = dashboardData.model_predictions || {};
  const recentLogs = Array.isArray(dashboardData.trade_logs) 
    ? dashboardData.trade_logs.slice(-10) 
    : [];

  if (isLoading) {
    return (
      <div className="dashboard-loading">
        <div className="loading-spinner"></div>
        <p>Loading Ensemble Trading Dashboard...</p>
      </div>
    );
  }

  return (
    <div className="trading-dashboard">
      {/* Header */}
      <header className="dashboard-header">
        <div className="header-main">
          <h1>🤖 Ensemble Trading Bot</h1>
          <div className="header-controls">
            <button 
              className={`mode-toggle ${dashboardData.trading_mode === 'LIVE' ? 'live-mode' : 'paper-mode'}`}
              onClick={toggleTradingMode}
            >
              {dashboardData.trading_mode} TRADING
            </button>
            <button className="update-btn" onClick={updateModels}>
              🔄 Update Models
            </button>
            <button className="reset-btn" onClick={resetPosition}>
              🗑️ Reset Position
            </button>
          </div>
        </div>
        <div className="header-subtitle">
          LSTM + CNN + SARIMAX Ensemble • 2% Target • 1% Stop-Loss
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
        {/* Price Cards */}
        <div className="metric-card price-card">
          <div className="card-header">
            <h3>📈 CE Option</h3>
            <span className="price-value">{dashboardData.ce_price?.toFixed(2) || '0.00'}</span>
          </div>
        </div>

        <div className="metric-card price-card">
          <div className="card-header">
            <h3>📉 PE Option</h3>
            <span className="price-value">{dashboardData.pe_price?.toFixed(2) || '0.00'}</span>
          </div>
        </div>

        {/* Balance Card */}
        <div className="metric-card balance-card">
          <div className="card-header">
            <h3>💰 Balance</h3>
            <span className="balance-value">{formatCurrency(performanceStats.current_balance)}</span>
          </div>
          <div className="return-indicator">
            <span className={`return-value ${(performanceStats.return_percentage || 0) >= 0 ? 'positive' : 'negative'}`}>
              {(performanceStats.return_percentage || 0).toFixed(2)}%
            </span>
            <div className="balance-change">
              {formatCurrency(performanceStats.total_return)} total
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
            <div className="position-details">
              <div>Active Position</div>
            </div>
          )}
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

      {/* Model Predictions - Simplified since we don't have this data yet */}
      <div className="predictions-section">
        <h2>🤖 Model Predictions</h2>
        <div className="models-grid">
          <div className="model-card">
            <div className="model-header">
              <h4>🧠 LSTM</h4>
              <span className="signal-indicator signal-neutral">
                PENDING
              </span>
            </div>
            <div className="model-confidence">
              Confidence: 0.0%
            </div>
          </div>

          <div className="model-card">
            <div className="model-header">
              <h4>🖼️ CNN</h4>
              <span className="signal-indicator signal-neutral">
                PENDING
              </span>
            </div>
            <div className="model-confidence">
              Confidence: 0.0%
            </div>
          </div>

          <div className="model-card">
            <div className="model-header">
              <h4>📊 SARIMAX</h4>
              <span className="signal-indicator signal-neutral">
                PENDING
              </span>
            </div>
            <div className="model-confidence">
              Confidence: 0.0%
            </div>
          </div>

          <div className="model-card ensemble-card">
            <div className="model-header">
              <h4>⚡ ENSEMBLE</h4>
              <span className="signal-indicator signal-ensemble">
                ANALYZING
              </span>
            </div>
            <div className="final-signal">
              Status: <strong>ACTIVE</strong>
            </div>
          </div>
        </div>
      </div>

      {/* Recent Trade Logs */}
      <div className="logs-section">
        <h2>📋 Recent Trade Activity</h2>
        <div className="logs-container">
          {recentLogs.length > 0 ? (
            recentLogs.map((log, index) => (
              <div key={index} className={`log-entry ${log.message.includes('EXIT') ? log.message.includes('STOP LOSS') ? 'log-loss' : 'log-profit' : 'log-info'}`}>
                <span className="log-time">
                  {log.timestamp ? new Date(log.timestamp).toLocaleTimeString() : 'N/A'}
                </span>
                <span className="log-message">{log.message || 'No message'}</span>
              </div>
            ))
          ) : (
            <div className="no-logs">No trade logs available</div>
          )}
        </div>
      </div>

      {/* Footer */}
      <footer className="dashboard-footer">
        <div className="footer-info">
          <span>🤖 Ensemble Trading Bot • LSTM + CNN + SARIMAX</span>
          <span>🎯 Target: 2% • 🛑 Stop-Loss: 1%</span>
          <span>📡 Connected: {dashboardData.trading_mode} Mode</span>
        </div>
        <div className="last-update">
          Last update: {new Date().toLocaleTimeString()}
        </div>
      </footer>
    </div>
  );
};

export default TradingDashboard;

// import React, { useState, useEffect, useRef } from 'react';
// import './TradingDashboard.css';

// const TradingDashboard = () => {
//   const [dashboardData, setDashboardData] = useState({
//     current_status: 'Loading...',
//     prices: { ce: 0, pe: 0 },
//     balance: 0,
//     performance_stats: {},
//     current_position: null,
//     model_predictions: {},
//     trade_logs: [],
//     order_status: 'complete',
//     trading_mode: 'PAPER',
//     consensus_mode: 'LSTM+CNN'
//   });
  
//   const [isLoading, setIsLoading] = useState(true);
//   const [error, setError] = useState('');
//   const intervalRef = useRef();

//   // Fetch data from Flask API
//   const fetchDashboardData = async () => {
//     try {
//       const response = await fetch('http://localhost:5000/dashboard_data');
//       if (!response.ok) throw new Error('Failed to fetch dashboard data');
      
//       const data = await response.json();
//       setDashboardData(data);
//       setError('');
//     } catch (err) {
//       setError('Connection error: ' + err.message);
//       console.error('Fetch error:', err);
//     } finally {
//       setIsLoading(false);
//     }
//   };

//   // Toggle trading mode
//   const toggleTradingMode = async () => {
//     try {
//       const newMode = dashboardData.trading_mode === 'PAPER' ? 'paper' : 'live';
//       const response = await fetch('http://localhost:5000/toggle_trading_mode', {
//         method: 'POST',
//         headers: {
//           'Content-Type': 'application/json',
//         },
//         body: JSON.stringify({ mode: newMode })
//       });
      
//       if (response.ok) {
//         const result = await response.json();
//         fetchDashboardData();
//         alert(result.message);
//       }
//     } catch (err) {
//       setError('Failed to toggle trading mode');
//     }
//   };

//   // Change consensus mode
//   const changeConsensusMode = async (newMode) => {
//     try {
//       const response = await fetch('http://localhost:5000/change_consensus_mode', {
//         method: 'POST',
//         headers: {
//           'Content-Type': 'application/json',
//         },
//         body: JSON.stringify({ consensus_mode: newMode })
//       });
      
//       if (response.ok) {
//         const result = await response.json();
//         fetchDashboardData();
//         alert(result.message);
//       }
//     } catch (err) {
//       setError('Failed to change consensus mode');
//     }
//   };

//   // Force a trade for testing
//   const forceTrade = async (type) => {
//     try {
//       const response = await fetch('http://localhost:5000/force_trade', {
//         method: 'POST',
//         headers: {
//           'Content-Type': 'application/json',
//         },
//         body: JSON.stringify({ type: type })
//       });
      
//       const result = await response.json();
//       if (response.ok) {
//         fetchDashboardData();
//         alert(result.message);
//       } else {
//         alert('Error: ' + result.message);
//       }
//     } catch (err) {
//       setError('Failed to force trade');
//     }
//   };

//   // Reset position
//   const resetPosition = async () => {
//     try {
//       const response = await fetch('http://localhost:5000/reset_position', {
//         method: 'POST',
//         headers: {
//           'Content-Type': 'application/json',
//         }
//       });
      
//       if (response.ok) {
//         fetchDashboardData();
//         alert('Position reset successfully');
//       }
//     } catch (err) {
//       setError('Failed to reset position');
//     }
//   };

//   useEffect(() => {
//     fetchDashboardData();
//     intervalRef.current = setInterval(fetchDashboardData, 2000);

//     return () => clearInterval(intervalRef.current);
//   }, []);

//   // Helper functions
//   const getSignalColor = (signal) => {
//     switch(signal) {
//       case 1: return 'signal-bullish';
//       case 2: return 'signal-bearish';
//       default: return 'signal-neutral';
//     }
//   };

//   const getSignalText = (signal) => {
//     switch(signal) {
//       case 1: return 'BULLISH';
//       case 2: return 'BEARISH';
//       default: return 'NEUTRAL';
//     }
//   };

//   const getPositionColor = (position) => {
//     return position ? 'position-active' : 'position-inactive';
//   };

//   const formatCurrency = (amount) => {
//     if (!amount && amount !== 0) return '₹0.00';
//     return new Intl.NumberFormat('en-IN', {
//       style: 'currency',
//       currency: 'INR',
//       minimumFractionDigits: 0,
//       maximumFractionDigits: 0
//     }).format(amount);
//   };

//   // Safe data access
//   const performanceStats = dashboardData.performance_stats || {};
//   const modelPredictions = dashboardData.model_predictions || {};
//   const recentLogs = Array.isArray(dashboardData.trade_logs) 
//     ? dashboardData.trade_logs.slice(-10) 
//     : [];

//   if (isLoading) {
//     return (
//       <div className="dashboard-loading">
//         <div className="loading-spinner"></div>
//         <p>Loading Ensemble Trading Dashboard...</p>
//       </div>
//     );
//   }

//   return (
//     <div className="trading-dashboard">
//       {/* Header */}
//       <header className="dashboard-header">
//         <div className="header-main">
//           <h1>🤖 Ensemble Trading Bot</h1>
//           <div className="header-controls">
//             <button 
//               className={`mode-toggle ${dashboardData.trading_mode === 'LIVE' ? 'live-mode' : 'paper-mode'}`}
//               onClick={toggleTradingMode}
//             >
//               {dashboardData.trading_mode} TRADING
//             </button>
//             <div className="consensus-controls">
//               <select 
//                 value={dashboardData.consensus_mode} 
//                 onChange={(e) => changeConsensusMode(e.target.value)}
//                 className="consensus-select"
//               >
//                 <option value="LSTM+CNN">LSTM+CNN</option>
//                 <option value="LSTM+SARIMAX">LSTM+SARIMAX</option>
//                 <option value="CNN+SARIMAX">CNN+SARIMAX</option>
//               </select>
//             </div>
//             <button className="reset-btn" onClick={resetPosition}>
//               🗑️ Reset Position
//             </button>
//             <div className="test-controls">
//               <button className="test-btn" onClick={() => forceTrade('CE')}>
//                 🧪 Test CE
//               </button>
//               <button className="test-btn" onClick={() => forceTrade('PE')}>
//                 🧪 Test PE
//               </button>
//             </div>
//           </div>
//         </div>
//         <div className="header-subtitle">
//           {dashboardData.consensus_mode} Ensemble • 2% Target • 1% Stop-Loss
//         </div>
//       </header>

//       {error && (
//         <div className="error-banner">
//           ⚠️ {error}
//         </div>
//       )}

//       {/* Main Status Bar */}
//       <div className="status-bar">
//         <div className="status-content">
//           <span className="status-text">{dashboardData.current_status}</span>
//           <span className={`order-status ${dashboardData.order_status}`}>
//             Order: {dashboardData.order_status?.toUpperCase()}
//           </span>
//         </div>
//       </div>

//       {/* Key Metrics Grid */}
//       <div className="metrics-grid">
//         {/* CE Option Card */}
//         <div className="metric-card price-card">
//           <div className="card-header">
//             <h3>📈 CE Option</h3>
//             <span className="price-value">{dashboardData.prices?.ce?.toFixed(2) || '0.00'}</span>
//           </div>
//           <div className="card-body">
//             <div className="price-change">
//               Call Option - Bullish
//             </div>
//           </div>
//         </div>

//         {/* PE Option Card */}
//         <div className="metric-card price-card">
//           <div className="card-header">
//             <h3>📉 PE Option</h3>
//             <span className="price-value">{dashboardData.prices?.pe?.toFixed(2) || '0.00'}</span>
//           </div>
//           <div className="card-body">
//             <div className="price-change">
//               Put Option - Bearish
//             </div>
//           </div>
//         </div>

//         {/* Balance Card */}
//         <div className="metric-card balance-card">
//           <div className="card-header">
//             <h3>💰 Balance</h3>
//             <span className="balance-value">{formatCurrency(performanceStats.current_balance)}</span>
//           </div>
//           <div className="card-body">
//             <div className="return-indicator">
//               <span className={`return-value ${(performanceStats.return_percentage || 0) >= 0 ? 'positive' : 'negative'}`}>
//                 {(performanceStats.return_percentage || 0).toFixed(2)}%
//               </span>
//               <div className="balance-change">
//                 {formatCurrency(performanceStats.total_return)} total
//               </div>
//             </div>
//           </div>
//         </div>

//         {/* Position Card */}
//         <div className="metric-card position-card">
//           <div className="card-header">
//             <h3>🎯 Current Position</h3>
//             <span className={`position-value ${getPositionColor(dashboardData.current_position)}`}>
//               {dashboardData.current_position ? dashboardData.current_position.type : 'FLAT'}
//             </span>
//           </div>
//           {dashboardData.current_position && (
//             <div className="card-body">
//               <div className="position-details">
//                 <div>Entry: {dashboardData.current_position.entry_price?.toFixed(2)}</div>
//                 <div>Current: {dashboardData.current_position.current_price?.toFixed(2)}</div>
//                 <div>Target: {dashboardData.current_position.target?.toFixed(2)}</div>
//                 <div>Stop Loss: {dashboardData.current_position.stop_loss?.toFixed(2)}</div>
//                 <div className={`pnl ${(dashboardData.current_position.pnl || 0) >= 0 ? 'positive' : 'negative'}`}>
//                   P&L: {formatCurrency(dashboardData.current_position.pnl)}
//                 </div>
//               </div>
//             </div>
//           )}
//         </div>
//       </div>

//       {/* Model Predictions */}
//       <div className="predictions-section">
//         <h2>🤖 Model Predictions - {dashboardData.consensus_mode}</h2>
//         <div className="models-grid">
//           {/* LSTM Model */}
//           <div className="model-card">
//             <div className="model-header">
//               <h4>🧠 LSTM</h4>
//               <span className={`signal-indicator ${getSignalColor(modelPredictions.lstm?.signal)}`}>
//                 {modelPredictions.lstm?.signal_text || 'NEUTRAL'}
//               </span>
//             </div>
//             <div className="model-confidence">
//               Confidence: {(modelPredictions.lstm?.confidence * 100 || 0).toFixed(1)}%
//             </div>
//             <div className="model-prediction">
//               Pred: {modelPredictions.lstm?.prediction?.toFixed(2) || '0.00'}
//             </div>
//           </div>

//           {/* CNN Model */}
//           <div className="model-card">
//             <div className="model-header">
//               <h4>🖼️ CNN</h4>
//               <span className={`signal-indicator ${getSignalColor(modelPredictions.cnn?.signal)}`}>
//                 {modelPredictions.cnn?.signal_text || 'NEUTRAL'}
//               </span>
//             </div>
//             <div className="model-confidence">
//               Confidence: {(modelPredictions.cnn?.confidence * 100 || 0).toFixed(1)}%
//             </div>
//             <div className="model-prediction">
//               Class Prob: {(modelPredictions.cnn?.confidence * 100 || 0).toFixed(1)}%
//             </div>
//           </div>

//           {/* SARIMAX Model */}
//           <div className="model-card">
//             <div className="model-header">
//               <h4>📊 SARIMAX</h4>
//               <span className={`signal-indicator ${getSignalColor(modelPredictions.sarimax?.signal)}`}>
//                 {modelPredictions.sarimax?.signal_text || 'NEUTRAL'}
//               </span>
//             </div>
//             <div className="model-confidence">
//               Confidence: {(modelPredictions.sarimax?.confidence * 100 || 0).toFixed(1)}%
//             </div>
//             <div className="model-prediction">
//               Pred: {modelPredictions.sarimax?.prediction?.toFixed(2) || '0.00'}
//             </div>
//           </div>

//           {/* Ensemble Summary */}
//           <div className="model-card ensemble-card">
//             <div className="model-header">
//               <h4>⚡ ENSEMBLE</h4>
//               <span className="signal-indicator signal-ensemble">
//                 ACTIVE
//               </span>
//             </div>
//             <div className="ensemble-info">
//               <div>Mode: <strong>{dashboardData.consensus_mode}</strong></div>
//               <div>Models: 3 Total</div>
//               <div>Status: <strong>RUNNING</strong></div>
//             </div>
//           </div>
//         </div>
//       </div>

//       {/* Performance Statistics */}
//       <div className="performance-section">
//         <h2>📊 Performance Statistics</h2>
//         <div className="stats-grid">
//           <div className="stat-item">
//             <span className="stat-label">Total Trades</span>
//             <span className="stat-value">{performanceStats.total_trades || 0}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Winning Trades</span>
//             <span className="stat-value positive">{performanceStats.winning_trades || 0}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Losing Trades</span>
//             <span className="stat-value negative">{performanceStats.losing_trades || 0}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Win Rate</span>
//             <span className="stat-value">{(performanceStats.win_rate || 0).toFixed(1)}%</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Total Return</span>
//             <span className={`stat-value ${(performanceStats.total_return || 0) >= 0 ? 'positive' : 'negative'}`}>
//               {formatCurrency(performanceStats.total_return)}
//             </span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Largest Win</span>
//             <span className="stat-value positive">{formatCurrency(performanceStats.largest_win)}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Largest Loss</span>
//             <span className="stat-value negative">{formatCurrency(performanceStats.largest_loss)}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Total Fees</span>
//             <span className="stat-value">{formatCurrency(performanceStats.total_fees_paid)}</span>
//           </div>
//           <div className="stat-item">
//             <span className="stat-label">Initial Balance</span>
//             <span className="stat-value">{formatCurrency(performanceStats.initial_balance)}</span>
//           </div>
//         </div>
//       </div>

//       {/* Recent Trade Logs */}
//       <div className="logs-section">
//         <h2>📋 Recent Trade Activity</h2>
//         <div className="logs-container">
//           {recentLogs.length > 0 ? (
//             recentLogs.map((log, index) => (
//               <div key={index} className={`log-entry ${log.message?.includes('EXIT') ? 
//                 log.message?.includes('STOP LOSS') ? 'log-loss' : 'log-profit' : 
//                 log.message?.includes('ENTRY') ? 'log-entry' : 'log-info'}`}>
//                 <span className="log-time">
//                   {log.timestamp ? new Date(log.timestamp).toLocaleTimeString() : 'N/A'}
//                 </span>
//                 <span className="log-message">{log.message || 'No message'}</span>
//               </div>
//             ))
//           ) : (
//             <div className="no-logs">No trade logs available</div>
//           )}
//         </div>
//       </div>

//       {/* Footer */}
//       <footer className="dashboard-footer">
//         <div className="footer-info">
//           <span>🤖 Ensemble Trading Bot • {dashboardData.consensus_mode}</span>
//           <span>🎯 Target: 2% • 🛑 Stop-Loss: 1%</span>
//           <span>📡 Connected: {dashboardData.trading_mode} Mode</span>
//         </div>
//         <div className="last-update">
//           Last update: {new Date().toLocaleTimeString()}
//         </div>
//       </footer>
//     </div>
//   );
// };

// export default TradingDashboard;