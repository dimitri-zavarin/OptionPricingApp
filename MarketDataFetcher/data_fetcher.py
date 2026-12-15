import os
import requests
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import statsmodels.api as sm


def load_skeleton_and_tickers(skeleton_csv="skeleton_W_matrix.csv"):
    """
    Reads the structural prior CSV and extracts the list of unique tickers and 
    the N x N binary mask dataframe. Automatically detects if the CSV is 
    formatted as an Edge List (From, To) or a full Adjacency Matrix.
    """
    print(f"\nParsing structural skeleton from '{skeleton_csv}'...")
    
    if not os.path.exists(skeleton_csv):
        raise FileNotFoundError(f"[ERROR] {skeleton_csv} not found in current directory!")
        
    df_raw = pd.read_csv(skeleton_csv)
    cols = [str(c).strip().lower() for c in df_raw.columns]
    
    if 'from' in cols and 'to' in cols:
        print("  ✓ Detected format: Directed Edge List (From, To)")
        from_col = df_raw.columns[cols.index('from')]
        to_col = df_raw.columns[cols.index('to')]
        
        raw_tickers = []
        for row in df_raw[[from_col, to_col]].values:
            for t in row:
                t_clean = str(t).strip().upper()
                if t_clean not in raw_tickers and t_clean != 'NAN':
                    raw_tickers.append(t_clean)
                    
        tickers = raw_tickers
        N = len(tickers)
        
        mask_df = pd.DataFrame(0.0, index=tickers, columns=tickers)
        for _, row in df_raw.iterrows():
            t = str(row[from_col]).strip().upper()
            f = str(row[to_col]).strip().upper()
            if f != 'NAN' and t != 'NAN':
                mask_df.loc[f, t] = 1.0
                
    else:
        print("  ✓ Detected format: N x N Adjacency Matrix")
        mask_df = pd.read_csv(skeleton_csv, index_col=0)
        tickers = [str(t).strip().upper() for t in mask_df.index]
        mask_df.index = tickers
        mask_df.columns = [str(t).strip().upper() for t in mask_df.columns]
        if not mask_df.index.is_unique or not mask_df.columns.is_unique or set(mask_df.columns) != set(tickers):
            raise ValueError("Skeleton adjacency matrix must have matching, unique row and column tickers.")
        mask_df = mask_df.loc[tickers, tickers]

    for ticker in tickers:
        mask_df.loc[ticker, ticker] = 1.0
    print(f"  ✓ Extracted {len(tickers)} unique assets: {tickers}")
    return tickers, mask_df


def get_dolthub_iv_history(tickers, lookback_days=252):
    """
    Queries DoltHub for historical implied volatility data using ticker-by-ticker requests.
    """
    print(f"\nQuerying DoltHub for Implied Volatility history of {len(tickers)} assets...")

    all_dfs = []
    api_url = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"

    for ticker in tickers:
        query = f"""
            SELECT date, act_symbol, iv_current
            FROM volatility_history
            WHERE act_symbol = '{ticker}'
            ORDER BY date DESC, act_symbol ASC
            LIMIT 1000
        """
        response = requests.get(api_url, params={'q': query})
        response.raise_for_status()

        data = response.json()
        if 'rows' in data and data['rows']:
            df_ticker = pd.DataFrame(data['rows'])
            all_dfs.append(df_ticker)
        else:
            print(f"  -> [WARNING] No historical IV data found for {ticker}")

    if not all_dfs:
        raise KeyError("DoltHub returned an empty data structure for all assets.")

    df = pd.concat(all_dfs, ignore_index=True)
    df['date'] = pd.to_datetime(df['date'])
    df['iv_current'] = df['iv_current'].astype(float)

    pivot_df = df.pivot(index='date', columns='act_symbol', values='iv_current').sort_index()
    missing_tickers = sorted(set(tickers) - set(pivot_df.columns))
    if missing_tickers:
        raise ValueError(f"Missing IV history for {', '.join(missing_tickers)}.")
    cleaned_df = pivot_df.loc[:, tickers].dropna().tail(lookback_days)

    print(f"  ✓ Retrieved {len(cleaned_df)} trading days of IV data for {len(cleaned_df.columns)} equities")
    return cleaned_df


def get_equity_price_history(tickers, lookback_days=252):
    """
    Fetches daily adjusted closing prices for equities from Yahoo Finance.
    """
    import yfinance as yf

    print(f"\nFetching equity price history for {len(tickers)} assets (For Return Correlations)...")
    
    try:
        df = yf.download(
            tickers=tickers,
            period=f'{lookback_days + 30}d',
            interval='1d',
            auto_adjust=True,
            progress=False
        )
        
        if isinstance(df.columns, pd.MultiIndex):
            if 'Close' in df.columns.levels[0]:
                price_data = df['Close']
            elif 'Adj Close' in df.columns.levels[0]:
                price_data = df['Adj Close']
            else:
                price_data = df.xs(df.columns.levels[0][0], axis=1, level=0)
        else:
            price_data = df['Close'] if 'Close' in df.columns else df
        
        if isinstance(price_data, pd.Series):
            price_data = price_data.to_frame()
            price_data.columns = [tickers[0]]
        
        price_data = price_data[tickers]
        cleaned_df = price_data.dropna().tail(lookback_days)
        
        print(f"  ✓ Retrieved {len(cleaned_df)} trading days of price data for {len(tickers)} equities")
        return cleaned_df
        
    except Exception as e:
        print(f"[ERROR] Failed to fetch equity prices: {e}")
        raise


def calculate_return_correlation_matrix(price_dataframe):
    """
    Calculates the N x N historical log-return correlation matrix from price data
    and computes its lower triangular Cholesky decomposition.
    """
    print("\nCalculating equity return correlation matrix from price history...")
    log_returns = np.log(price_dataframe / price_dataframe.shift(1)).dropna()
    correlation_matrix = log_returns.corr().values
    
    print("  → Ensuring positive semi-definiteness via eigenvalue correction...")
    eigenvalues, eigenvectors = np.linalg.eigh(correlation_matrix)
    eigenvalues[eigenvalues < 1e-10] = 1e-10 
    correlation_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    standard_deviations = np.sqrt(np.diag(correlation_matrix))
    correlation_matrix /= np.outer(standard_deviations, standard_deviations)
    
    try:
        L = np.linalg.cholesky(correlation_matrix)
        print("  ✓ Cholesky decomposition successful")
    except np.linalg.LinAlgError as e:
        print(f"  [WARNING] Correlation matrix is not positive definite after adjustment: {e}")
        raise
    
    return correlation_matrix, L


def export_cholesky_matrix_to_csv(cholesky_L, tickers, output_filename="cholesky_L_matrix.csv"):
    """Exports the lower triangular Cholesky decomposition matrix L to CSV format."""
    L_df = pd.DataFrame(cholesky_L, index=tickers, columns=tickers)
    L_df.to_csv(output_filename)
    print(f"\n✓ Exported Cholesky decomposition matrix L to '{output_filename}'")


def fit_constrained_var(iv_dataframe, mask_df, lags=1):
    """
    Fits an equation-by-equation constrained VAR(1) of IV changes where lag coefficients
    for disallowed edges in mask_df are strictly forced to 0.0 during OLS estimation.
    
    @param iv_dataframe: Time series of implied volatilities
    @param mask_df: Binary mask where 1.0 indicates allowed relationships
    @param lags: Number of lags (default: 1)
    @return: ConstrainedVARResults object with coefficients and residual covariance
    """
    if lags != 1:
        raise ValueError("The constrained VAR supports exactly one lag.")

    changes = iv_dataframe.sort_index().diff()
    tickers = changes.columns
    mask_df = mask_df.loc[tickers, tickers]
    N = len(tickers)
    Y = changes.iloc[2:].to_numpy()
    X_lag1 = changes.iloc[1:-1].to_numpy()
    T = len(Y)
    if not np.isfinite(Y).all() or not np.isfinite(X_lag1).all():
        raise ValueError("IV history must contain finite, aligned levels.")
    
    A1_constrained = np.zeros((N, N))
    residuals = np.zeros((T, N))
    
    for i in range(N):
        # Identify allowed transmitters into asset i (row i in econometric mask)
        allowed_indices = np.where(mask_df.iloc[i, :].values == 1.0)[0]
        if T <= len(allowed_indices) + 1:
            raise ValueError(f"Insufficient IV history to fit the VAR equation for {tickers[i]}.")
        
        X_restricted = X_lag1[:, allowed_indices]
        X_restricted_with_const = sm.add_constant(X_restricted, has_constant='add')
        
        model_i = sm.OLS(Y[:, i], X_restricted_with_const).fit()
        residuals[:, i] = model_i.resid
        
        coeffs = model_i.params[1:]
        for idx, col_idx in enumerate(allowed_indices):
            A1_constrained[i, col_idx] = coeffs[idx]
            
    sigma_u = np.cov(residuals, rowvar=False)
    
    class ConstrainedVARResults:
        def __init__(self, A1, sigma_u):
            self.A1 = A1
            self.sigma_u = type('SigmaU', (), {'values': sigma_u})()
            self.N = A1.shape[0]
            
        def ma_rep(self, maxn=10):
            A_ma = np.zeros((maxn, self.N, self.N))
            A_curr = np.eye(self.N)
            for h in range(maxn):
                A_ma[h] = A_curr
                A_curr = A_curr @ self.A1
            return A_ma

    return ConstrainedVARResults(A1_constrained, sigma_u)


def generate_hybrid_W_matrix(iv_dataframe, tickers, mask_df, lags=1):
    """
    Use constrained VAR(1) coefficients as spillover weights.
    Skeleton mask is applied during fitting, so we get pure structural constraints.
    """
    print(f"\nBuilding W matrix from Constrained VAR(1) coefficients...")
    
    iv_dataframe = iv_dataframe[tickers]
    N = len(tickers)
    
    print("  ✓ Fitting Structurally Constrained VAR(1)...")
    constrained_results = fit_constrained_var(iv_dataframe, mask_df, lags=lags)
    
    # Get the VAR coefficient matrix (already has skeleton applied)
    A1 = constrained_results.A1
    
    # Take absolute values (spillovers are magnitudes)
    W_raw = np.abs(A1)
    
    # Apply small threshold to remove numerical noise
    W_raw[W_raw < 0.001] = 0.0
    
    # Normalize to row-stochastic
    W_final = np.zeros((N, N))
    for i in range(N):
        row_sum = np.sum(W_raw[i, :])
        if row_sum > 1e-9:
            W_final[i, :] = W_raw[i, :] / row_sum
        else:
            W_final[i, i] = 1.0
    
    return pd.DataFrame(W_final, index=tickers, columns=tickers)


def visualize_network_matrix(W_matrix, tickers, output_filename="W_matrix_network.png", weight_threshold=0.01):
    """Visualizes the network matrix W as a clean directed graph."""
    print(f"\nGenerating network visualization: {output_filename}...")
    
    W_array = W_matrix.values if hasattr(W_matrix, 'values') else W_matrix
    G = nx.DiGraph()
    G.add_nodes_from(tickers)
    
    for i, recipient in enumerate(tickers):
        for j, transmitter in enumerate(tickers):
            if i != j:  
                weight = W_array[i, j] 
                if weight >= weight_threshold:  
                    G.add_edge(transmitter, recipient, weight=weight)
    
    fig, ax = plt.subplots(figsize=(12, 12))
    pos = nx.circular_layout(G)
    
    nx.draw_networkx_nodes(G, pos, node_color='#1E3A8A', edgecolors='black', linewidths=1.5, node_size=2400, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=11, font_weight='bold', font_color='white', ax=ax)
    
    weights = [G[u][v]['weight'] for u, v in G.edges()]
    min_w = min(weights) if weights else 0.01
    max_w = max(weights) if weights else 1.0
    
    rad = 0.18
    
    for u, v, data in G.edges(data=True):
        w = data['weight']
        norm_w = (w - min_w) / (max_w - min_w) if max_w > min_w else 0.5
        linewidth = 0.8 + 6.7 * (norm_w ** 1.2)
        alpha = 0.35 + 0.60 * norm_w
        mutation_scale = 12 + 12 * norm_w
        
        arrow = mpatches.FancyArrowPatch(
            pos[u], pos[v],
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color="#2563EB" if norm_w > 0.5 else "#4B5563",
            alpha=alpha,
            shrinkA=22,
            shrinkB=22
        )
        ax.add_patch(arrow)
    
    ax.set_title("Network Volatility Spillover Topology (W)", fontsize=18, fontweight='bold', pad=25)
    ax.axis('off')
    
    legend_text = (
        f"Edge Threshold: {weight_threshold:.2f}\n"
        f"Total Active Edges: {len(G.edges())}\n"
        f"Line Thickness ∝ Spillover Weight\n"
        f"Blue Lines = Primary Spillovers (>50% max)"
    )
    ax.text(0.01, 0.99, legend_text, transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='square,pad=0.5', facecolor='#F8F9FA', edgecolor='#CBD5E1'))
    
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved clean network visualization to '{output_filename}'")
    plt.close()


def print_network_statistics(W_matrix, tickers):
    """Prints statistics about the network structure."""
    W_array = W_matrix.values if hasattr(W_matrix, 'values') else W_matrix
    print("\n[NETWORK STATISTICS]")
    print(f"  Total assets: {len(tickers)}")
    
    off_diagonal = W_array.copy()
    np.fill_diagonal(off_diagonal, 0)
    num_edges = np.sum(off_diagonal > 1e-6)
    
    print(f"  Total directed edges (weight > 1e-6): {num_edges}")
    print(f"  Network density: {num_edges / (len(tickers) * (len(tickers) - 1)):.2%}")
    print(f"\n  In-degree (incoming spillovers) and Out-degree (outgoing spillovers):")
    print(f"  {'Ticker':<10} {'In-Degree':<15} {'Out-Degree':<15}")
    print(f"  {'-'*40}")
    
    for i, ticker in enumerate(tickers):
        # Row [i, :] = In-Degree (Receptions)
        in_degree = np.sum(off_diagonal[i, :] > 1e-6)
        
        # Column [:, i] = Out-Degree (Transmissions)
        out_degree = np.sum(off_diagonal[:, i] > 1e-6)
        
        print(f"  {ticker:<10} {in_degree:<15} {out_degree:<15}")


# --- EXECUTION FLOW ---
if __name__ == "__main__":
    skeleton_csv_path = "skeleton_W_matrix.csv"
    
    try:
        # 1. Parse tickers and mask dynamically from skeleton CSV
        target_tickers, structural_mask_df = load_skeleton_and_tickers(skeleton_csv_path)
        
        # 2. Fetch price history (for Cholesky return correlations)
        equity_prices = get_equity_price_history(target_tickers, lookback_days=252)
        correlation_matrix, cholesky_L = calculate_return_correlation_matrix(equity_prices)
        
        # 3. Fetch DoltHub IV history (for Network W matrix)
        real_market_ivs = get_dolthub_iv_history(target_tickers, lookback_days=252)
        
        # 4. Generate hybrid W matrix using parsed mask & DoltHub IVs
        W_matrix = generate_hybrid_W_matrix(real_market_ivs, target_tickers, 
                                            mask_df=structural_mask_df, 
                                            lags=1)
        export_cholesky_matrix_to_csv(cholesky_L, target_tickers, "cholesky_L_matrix.csv")
        
        print("\n=== FINAL ROW-STOCHASTIC W MATRIX ===")
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        print(W_matrix.round(4))
        
        W_matrix.to_csv("calibrated_W_matrix.csv")
        print("\n✓ Saved network matrix to 'calibrated_W_matrix.csv'.")
        
        # 5. Visualize the network
        visualize_network_matrix(W_matrix, target_tickers, 
                                output_filename="W_matrix_network.png",
                                weight_threshold=0.01)
        
        # 6. Print network statistics
        print_network_statistics(W_matrix, target_tickers)
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETE")
        print("="*60)
        
    except Exception as e:
        print(f"\n[FATAL] Pipeline Exception: {e}")
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
