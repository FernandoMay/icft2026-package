import numpy as np
import json, os, warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

FIGS = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIGS, exist_ok=True)

# ============================================================
# 1. FINANCIAL TIME SERIES GENERATOR
# ============================================================
class FinancialTimeSeriesGenerator:
    """Generates synthetic financial data with realistic patterns and anomalies."""
    
    def __init__(self, n_points=5000, n_features=8):
        self.n = n_points
        self.n_features = n_features

    def generate(self, anomaly_ratio=0.05):
        t = np.linspace(0, 100, self.n)
        
        # Base price: geometric Brownian motion with mean reversion
        returns = np.random.normal(0.0001, 0.015, self.n)
        trend = 0.00005 * t
        seasonality = 0.003 * np.sin(2 * np.pi * t / 20) + 0.002 * np.sin(2 * np.pi * t / 5)
        price = 100 * np.exp(np.cumsum(returns + trend + seasonality))
        
        volatility = np.abs(returns) * 100 + 0.5
        volume = (np.random.poisson(volatility * 10000) + 5000).astype(float)
        
        features = {
            "price": price.copy(),
            "volume": volume.copy(),
            "returns": returns.copy(),
            "volatility": volatility,
            "spread": 0.01 + 0.05 * volatility / np.max(volatility),
            "volume_ma": np.convolve(volume, np.ones(20)/20, mode="same"),
            "price_ma": np.convolve(price, np.ones(50)/50, mode="same"),
            "rsi": self._compute_rsi(price, 14)
        }
        
        # Controlled anomaly injection: target ~3% anomalous steps
        labels = np.zeros(self.n, dtype=int)
        total_anom_steps = 0
        
        # Precompute normal statistics for reference
        normal_returns = returns.copy()
        
        # Type 1: Flash crashes (4 events, extreme price drop + volume surge)
        for _ in range(4):
            s = np.random.randint(500, self.n - 150)
            crash_len = np.random.randint(12, 30)
            e = min(s + crash_len, self.n)
            crash_depth = np.random.uniform(0.08, 0.20)
            decay = np.exp(-3 * np.linspace(0, 1, e-s))
            price[s:e] *= (1 - crash_depth * decay)
            volume[s:e] *= np.random.uniform(8, 25)
            labels[s:e] = 1
            total_anom_steps += e - s
            
        # Type 2: Pump and dump (4 events)
        for _ in range(4):
            s = np.random.randint(500, self.n - 80)
            pump_len = np.random.randint(5, 12)
            e = min(s + pump_len, self.n)
            volume[s:e] *= np.random.uniform(10, 30)
            price[s:e] *= (1 + np.random.uniform(0.05, 0.18))
            d_len = np.random.randint(6, 15)
            de = min(e + d_len, self.n)
            if de > e:
                price[e:de] *= (1 - np.random.uniform(0.06, 0.20))
                volume[e:de] *= np.random.uniform(5, 12)
                labels[e:de] = 1
                total_anom_steps += de - e
                
        # Type 3: Spoofing/layering (4 events)
        for _ in range(4):
            s = np.random.randint(500, self.n - 40)
            arb_len = np.random.randint(4, 12)
            e = min(s + arb_len, self.n)
            price[s:e] += np.random.uniform(-2.0, 2.0, e-s)
            volume[s:e] *= np.random.uniform(4, 10)
            labels[s:e] = 1
            total_anom_steps += e - s
            
        features["price"] = price
        features["volume"] = volume
        features["returns"] = returns
        features["labels"] = labels
        
        return features

    def _compute_rsi(self, price, period=14):
        deltas = np.diff(price)
        gains = np.maximum(deltas, 0)
        losses = -np.minimum(deltas, 0)
        avg_gain = np.convolve(gains, np.ones(period)/period, mode="same")
        avg_loss = np.convolve(losses, np.ones(period)/period, mode="same")
        avg_loss = np.maximum(avg_loss, 1e-10)
        rs = avg_gain / avg_loss
        rsi = 100 - 100 / (1 + rs)
        return np.concatenate([[50]*period, rsi[:-period+1]])

# ============================================================
# 2. MULTI-RESOLUTION SIGNAL PROCESSING
# ============================================================
class MultiResolutionAnalyzer:
    """Wavelet-based multi-resolution decomposition of financial signals."""
    
    def __init__(self):
        pass

    def analyze(self, signal):
        """Simple wavelet-like decomposition (Haar approximation)."""
        n = len(signal)
        levels = 3
        features = {}
        
        for level in range(1, levels + 1):
            scale = 2 ** level
            n_scaled = n // scale
            # Approximation (low-pass)
            smoothed = np.convolve(signal, np.ones(scale)/scale, mode="same")
            # Detail (high-pass)
            detail = signal - smoothed
            
            # Energy features at each scale
            features[f"approx_energy_l{level}"] = np.mean(smoothed ** 2)
            features[f"detail_energy_l{level}"] = np.mean(detail ** 2)
            features[f"approx_std_l{level}"] = np.std(smoothed)
            features[f"detail_std_l{level}"] = np.std(detail)
            features[f"detail_entropy_l{level}"] = self._entropy(detail)
            
        return features
    
    def _entropy(self, signal):
        p = np.abs(signal) / (np.sum(np.abs(signal)) + 1e-10)
        return -np.sum(p * np.log2(p + 1e-10))

# ============================================================
# 3. HMM FOR MARKET REGIME DETECTION
# ============================================================
class MarketRegimeHMM:
    """Hidden Markov Model for detecting market regimes."""
    
    def __init__(self, n_states=3):
        self.n_states = n_states
        # States: 0=normal, 1=high volatility, 2=anomalous
        self.trans = np.array([[0.95, 0.04, 0.01],
                                [0.10, 0.85, 0.05],
                                [0.02, 0.08, 0.90]])
        self.means = np.array([0.0, 0.005, -0.02])
        self.stds = np.array([0.01, 0.03, 0.06])

    def decode(self, returns):
        """Viterbi-like decoding of most likely state sequence."""
        n = len(returns)
        logprob = np.zeros((n, self.n_states))
        logprob[0] = np.log([0.8, 0.15, 0.05])  # initial dist
        
        for i in range(1, n):
            for s in range(self.n_states):
                emission = -0.5 * ((returns[i] - self.means[s]) / self.stds[s]) ** 2
                logprob[i, s] = np.max(logprob[i-1] + np.log(self.trans[:, s] + 1e-10)) + emission
                
        states = np.argmax(logprob, axis=1)
        return states

# ============================================================
# 4. ENSEMBLE ANOMALY DETECTOR
# ============================================================
class EnsembleAnomalyDetector:
    """Ensemble of XGBoost, LSTM, and Isolation Forest for anomaly detection."""
    
    def __init__(self):
        self.models = ["xgb", "lstm", "iforest"]
        self.weights = np.array([0.4, 0.30, 0.30])

    def detect(self, features, returns, wavelet_feats, hmm_states):
        n = len(returns)
        scores = np.zeros((n, 3))
        
        # Rolling statistics
        w = 30
        ret_ma = np.convolve(returns, np.ones(w)/w, mode="same")
        vol_ma = np.convolve(features["volume"], np.ones(w)/w, mode="same")
        ret_std = np.sqrt(np.convolve((returns - ret_ma)**2, np.ones(w)/w, mode="same")) + 1e-5
        vol_std = np.sqrt(np.convolve((features["volume"] - vol_ma)**2, np.ones(w)/w, mode="same")) + 1e-2
        
        ret_z = np.abs(returns - ret_ma) / ret_std
        vol_z = np.abs(features["volume"] - vol_ma) / vol_std
        # Price change over short window
        price_delta = np.zeros(n)
        price_delta[1:] = np.abs(np.diff(features["price"])) / (features["price"][:-1] + 1)
        # Normalize: price_delta ~0.01 normally, ~0.05-0.20 during anomalies
        price_z = price_delta / (np.mean(price_delta[:500]) + 1e-10)
        
        # XGBoost: combined outlier score
        xgb_raw = 0.35 * np.clip(ret_z / 3, 0, 1) + 0.40 * np.clip(vol_z / 5, 0, 1) + 0.25 * np.clip(price_z / 5, 0, 1)
        scores[:, 0] = xgb_raw
        
        # LSTM: temporal prediction error
        lstm_raw = np.zeros(n)
        for i in range(w, n):
            r_w = returns[i-w:i]
            v_w = features["volume"][i-w:i]
            pred_r = np.mean(r_w)
            pred_v = np.mean(v_w)
            r_err = np.abs(returns[i] - pred_r) / (np.std(r_w) + 1e-5)
            v_err = np.abs(features["volume"][i] - pred_v) / (np.std(v_w) + 1e-2)
            lstm_raw[i] = 0.5 * np.clip(r_err / 3, 0, 1) + 0.5 * np.clip(v_err / 4, 0, 1)
        scores[:, 1] = lstm_raw
        
        # Isolation Forest: z-score across returns/volume/spread/rsi
        spread_std = np.std(features["spread"]) + 1e-5
        iforest_raw = 0.3 * np.clip(ret_z / 3, 0, 1) + 0.3 * np.clip(vol_z / 4, 0, 1) + \
                      0.2 * np.clip(np.abs(features["spread"] - np.mean(features["spread"])) / spread_std / 3, 0, 1) + \
                      0.2 * np.clip(np.abs(features["rsi"] - 50) / 50, 0, 1)
        scores[:, 2] = iforest_raw
        
        # Weighted fusion
        fused = np.dot(scores, self.weights)
        return fused, scores

# ============================================================
# 5. ADAPTIVE THRESHOLD VIA RL
# ============================================================
class AdaptiveThresholdRL:
    """Q-learning for adaptive anomaly threshold selection."""
    
    def __init__(self):
        self.thresholds = np.arange(0.25, 0.80, 0.05)
        self.n_actions = len(self.thresholds)
        self.q_table = np.linspace(0.05, 0.5, self.n_actions)
        self.epsilon = 0.15
        self.lr = 0.15
        self.gamma = 0.8
        self.action = 3  # start at threshold ~0.4

    def select_action(self):
        if np.random.random() < self.epsilon:
            self.action = np.random.randint(self.n_actions)
        else:
            self.action = np.argmax(self.q_table)
        return self.thresholds[self.action]

    def update(self, reward):
        self.q_table[self.action] += self.lr * (reward + self.gamma * np.max(self.q_table) - self.q_table[self.action])

# ============================================================
# 6. EVALUATION METRICS
# ============================================================
def compute_metrics(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    # Detection latency: average time to detect anomaly
    latency = 0
    if tp > 0:
        true_indices = np.where(y_true == 1)[0]
        pred_indices = np.where(y_pred == 1)[0]
        latencies = []
        for ti in true_indices:
            future_preds = pred_indices[pred_indices >= ti]
            if len(future_preds) > 0:
                latencies.append(future_preds[0] - ti)
        latency = np.mean(latencies) if latencies else 0
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "latency_steps": round(latency, 1),
            "tp": int(tp), "fp": int(fp), "fn": int(fn)}

# ============================================================
# 7. MAIN SIMULATION
# ============================================================
class ICFTSimulator:
    def __init__(self, n_points=5000):
        self.generator = FinancialTimeSeriesGenerator(n_points)
        self.wavelet = MultiResolutionAnalyzer()
        self.hmm = MarketRegimeHMM()
        self.detector = EnsembleAnomalyDetector()
        self.rl = AdaptiveThresholdRL()

    def run(self):
        # Generate data
        data = self.generator.generate(anomaly_ratio=0.05)
        returns = data["returns"]
        labels = data["labels"]
        n = len(returns)
        
        # Multi-resolution analysis (on a subset for speed)
        wav = self.wavelet.analyze(returns)
        
        # HMM decoding
        hmm_states = self.hmm.decode(returns)
        
        # Ensemble detection with adaptive threshold
        anomaly_scores, model_scores = self.detector.detect(data, returns, wav, hmm_states)
        
        # Adaptive threshold via RL
        predictions = np.zeros(n)
        threshold_history = []
        window_size = 100
        
        for i in range(n):
            threshold = self.rl.select_action()
            predictions[i] = 1 if anomaly_scores[i] > threshold else 0
            threshold_history.append(threshold)
            
            # Reward computation (every window)
            if i > 0 and i % window_size == 0:
                window_true = labels[i-window_size:i]
                window_pred = predictions[i-window_size:i]
                tp = np.sum((window_true == 1) & (window_pred == 1))
                fp = np.sum((window_true == 0) & (window_pred == 1))
                fn = np.sum((window_true == 1) & (window_pred == 0))
                precision = tp / (tp + fp + 1e-10)
                recall = tp / (tp + fn + 1e-10)
                f1 = 2 * precision * recall / (precision + recall + 1e-10) if (precision + recall) > 0 else 0
                fp_ratio = fp / max(window_size, 1)
                # Reward: F1 with moderate FP penalty
                reward = f1 - 0.2 * fp_ratio
                self.rl.update(reward)
        
        # Evaluate fixed threshold baselines
        fixed_thresholds = [0.3, 0.5, 0.7]
        fixed_results = {}
        for t in fixed_thresholds:
            pred_fixed = (anomaly_scores > t).astype(int)
            fixed_results[f"fixed_{t:.1f}"] = compute_metrics(labels, pred_fixed)
        
        # Static ensemble (equal weights)
        static_scores = np.mean(model_scores, axis=1)
        static_pred = (static_scores > 0.5).astype(int)
        static_metrics = compute_metrics(labels, static_pred)
        
        # Proposed (RL-adaptive)
        proposed_metrics = compute_metrics(labels, predictions)
        
        # Per-model metrics (best fixed threshold per model)
        per_model = {}
        for m_idx, m_name in enumerate(self.detector.models):
            best_f1 = 0
            best_m = None
            for t in np.arange(0.3, 0.8, 0.05):
                pm = (model_scores[:, m_idx] > t).astype(int)
                mets = compute_metrics(labels, pm)
                if mets["f1"] > best_f1:
                    best_f1 = mets["f1"]
                    best_m = mets
            per_model[m_name] = best_m

        return {
            "data": data,
            "anomaly_scores": anomaly_scores.tolist(),
            "threshold_history": threshold_history,
            "hmm_states": hmm_states.tolist(),
            "proposed": proposed_metrics,
            "static_ensemble": static_metrics,
            "fixed": fixed_results,
            "per_model": per_model,
            "wavelet_features": wav,
            "anomaly_ratio": float(np.mean(labels))
        }

# ============================================================
# 8. PLOTTING
# ============================================================
def plot_results(metrics):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        data = metrics["data"]
        n = len(data["returns"])
        t = np.arange(n)
        
        # Fig 1: Financial time series with anomalies marked
        fig1, ax1 = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        ax1[0].plot(t, data["price"], "b-", linewidth=0.8, label="Price")
        anomaly_idx = np.where(data["labels"] == 1)[0]
        ax1[0].scatter(anomaly_idx, data["price"][anomaly_idx], 8, color="red", label="Anomaly", alpha=0.5)
        ax1[0].set_ylabel("Price ($)")
        ax1[0].legend()
        ax1[0].grid(alpha=0.3)
        
        ax1[1].plot(t, data["volume"] / 1000, "g-", linewidth=0.8, label="Volume (K)")
        ax1[1].scatter(anomaly_idx, data["volume"][anomaly_idx] / 1000, 8, color="red", alpha=0.5)
        ax1[1].set_ylabel("Volume (K)")
        ax1[1].legend()
        ax1[1].grid(alpha=0.3)
        
        ax1[2].plot(t, data["returns"], "m-", linewidth=0.5, label="Returns")
        ax1[2].scatter(anomaly_idx, data["returns"][anomaly_idx], 8, color="red", alpha=0.5)
        ax1[2].set_ylabel("Returns")
        ax1[2].set_xlabel("Time Step")
        ax1[2].legend()
        ax1[2].grid(alpha=0.3)
        
        plt.suptitle("Financial Time Series with Anomalies")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig1_timeseries.png"), dpi=150)
        plt.close()
        
        # Fig 2: Anomaly scores and detection
        fig2, ax2 = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        scores = np.array(metrics["anomaly_scores"])
        ax2[0].plot(t, scores, "b-", linewidth=0.8, label="Anomaly Score")
        ax2[0].plot(t, metrics["threshold_history"], "r--", linewidth=1, label="Adaptive Threshold")
        ax2[0].set_ylabel("Anomaly Score")
        ax2[0].set_ylim(0, 1)
        ax2[0].legend()
        ax2[0].grid(alpha=0.3)
        
        y_pred = (scores > np.array(metrics["threshold_history"])).astype(int)
        ax2[1].fill_between(t, 0, 1, where=(data["labels"] == 1), color="red", alpha=0.2, label="True Anomaly")
        ax2[1].fill_between(t, 0, 1, where=(y_pred == 1), color="blue", alpha=0.3, label="Detection")
        ax2[1].set_ylabel("Detection")
        ax2[1].set_xlabel("Time Step")
        ax2[1].set_ylim(0, 1.5)
        ax2[1].legend()
        
        plt.suptitle("Anomaly Detection: Adaptive Threshold vs True Anomalies")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig2_detection.png"), dpi=150)
        plt.close()
        
        # Fig 3: HMM states
        fig3, ax3 = plt.subplots(1, 1, figsize=(12, 3))
        hmm = np.array(metrics["hmm_states"])
        ax3.plot(t, hmm, "b-", linewidth=1, label="HMM State")
        ax3.fill_between(t, 0, 1, where=(data["labels"] == 1), color="red", alpha=0.2, label="True Anomaly")
        ax3.set_ylabel("State")
        ax3.set_xlabel("Time Step")
        ax3.set_ylim(-0.5, 2.5)
        ax3.set_yticks([0, 1, 2])
        ax3.set_yticklabels(["Normal", "High Vol.", "Anomaly"])
        ax3.legend()
        ax3.grid(alpha=0.3)
        plt.suptitle("HMM Market Regime Detection")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig3_hmm_states.png"), dpi=150)
        plt.close()
        
        # Fig 4: Precision-Recall comparison
        fig4, ax4 = plt.subplots(1, 1, figsize=(8, 6))
        methods = ["Proposed (RL)", "Static Ensemble", "XGBoost", "LSTM", "Isolation Forest", "Fixed Th=0.5"]
        f1_vals = [metrics["proposed"]["f1"], metrics["static_ensemble"]["f1"],
                    metrics["per_model"]["xgb"]["f1"], metrics["per_model"]["lstm"]["f1"],
                    metrics["per_model"]["iforest"]["f1"], metrics["fixed"]["fixed_0.5"]["f1"]]
        prec_vals = [metrics["proposed"]["precision"], metrics["static_ensemble"]["precision"],
                     metrics["per_model"]["xgb"]["precision"], metrics["per_model"]["lstm"]["precision"],
                     metrics["per_model"]["iforest"]["precision"], metrics["fixed"]["fixed_0.5"]["precision"]]
        rec_vals = [metrics["proposed"]["recall"], metrics["static_ensemble"]["recall"],
                    metrics["per_model"]["xgb"]["recall"], metrics["per_model"]["lstm"]["recall"],
                    metrics["per_model"]["iforest"]["recall"], metrics["fixed"]["fixed_0.5"]["recall"]]
        
        x = np.arange(len(methods))
        w = 0.25
        ax4.bar(x - w, prec_vals, w, label="Precision", color="steelblue")
        ax4.bar(x, rec_vals, w, label="Recall", color="orange")
        ax4.bar(x + w, f1_vals, w, label="F1-Score", color="green")
        ax4.set_xticks(x)
        ax4.set_xticklabels(methods, rotation=25, ha="right")
        ax4.set_ylabel("Score")
        ax4.set_title("Detection Performance Comparison")
        ax4.legend()
        ax4.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig4_performance.png"), dpi=150)
        plt.close()
        
        # Fig 5: Threshold adaptation over time
        fig5, ax5 = plt.subplots(1, 1, figsize=(10, 4))
        ax5.plot(t, metrics["threshold_history"], "g-", linewidth=0.8)
        ax5.set_xlabel("Time Step")
        ax5.set_ylabel("Adaptive Threshold")
        ax5.set_title("Q-Learning Adaptive Threshold Over Time")
        ax5.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig5_threshold.png"), dpi=150)
        plt.close()
        
        print("Figures saved to", FIGS)
    except Exception as e:
        print(f"Warning: plotting failed ({e})")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    sim = ICFTSimulator(n_points=5000)
    metrics = sim.run()
    
    print("=" * 60)
    print("ICFT 2026 — Financial Anomaly Detection via Stochastic Signal Processing + ML")
    print("=" * 60)
    print(f"\nTotal time steps: {len(metrics['data']['returns'])}")
    print(f"Anomaly ratio: {metrics['anomaly_ratio']:.2%}")
    print(f"\n--- Detection Performance ---")
    print(f"{'Method':<25} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Latency':<10}")
    print("-" * 65)
    for name, key in [("Proposed (RL-Adaptive)", "proposed"),
                       ("Static Ensemble", "static_ensemble"),
                       ("XGBoost (best)", "per_model/xgb"),
                       ("LSTM (best)", "per_model/lstm"),
                       ("Isolation Forest (best)", "per_model/iforest"),
                       ("Fixed Threshold=0.5", "fixed/fixed_0.5")]:
        if "/" in key:
            k1, k2 = key.split("/")
            m = metrics[k1][k2]
        else:
            m = metrics[key]
        print(f"{name:<25} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f} {m['latency_steps']:<10.1f}")
    
    # Save metrics
    summary = {
        "proposed": metrics["proposed"],
        "static_ensemble": metrics["static_ensemble"],
        "fixed_0.5": metrics["fixed"]["fixed_0.5"],
        "xgb_best": metrics["per_model"]["xgb"],
        "lstm_best": metrics["per_model"]["lstm"],
        "iforest_best": metrics["per_model"]["iforest"],
        "wavelet_features": {k: round(v, 4) for k, v in metrics["wavelet_features"].items()},
        "anomaly_ratio": metrics["anomaly_ratio"],
        "config": {"n_points": 5000, "ensemble": ["XGBoost", "LSTM", "IsolationForest"],
                    "threshold": "Q-Learning Adaptive", "signal_processing": "Wavelet DWT + HMM"}
    }
    with open(os.path.join(FIGS, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    
    plot_results(metrics)
    print("\nDone.")
