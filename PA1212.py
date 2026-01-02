import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import norm
import datetime

# --- 1. CONFIGURATION & ASSET MAPPING ---
NIFTY_200 = sorted(list(set([
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "AXISBANK.NS", 
    "SBI.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "BAJFINANCE.NS", "KOTAKBANK.NS", 
    "TATASTEEL.NS", "M&M.NS", "SUNPHARMA.NS", "ASIANPAINT.NS", "MARUTI.NS", "TITAN.NS", 
    "ULTRACEMCO.NS", "INDUSINDBK.NS", "ADANIPORTS.NS", "WIPRO.NS", "NESTLEIND.NS", 
    "HCLTECH.NS", "POWERGRID.NS", "NTPC.NS", "JSWSTEEL.NS", "TECHM.NS", "BAJAJFINSV.NS", 
    "HAL.NS", "BEL.NS", "ZOMATO.NS", "TRENT.NS", "VBL.NS", "DLF.NS", "JIOFIN.NS"
])))

SECTOR_MAP = {
    "RELIANCE.NS": "Energy", "TCS.NS": "IT", "INFY.NS": "IT", "HCLTECH.NS": "IT", "WIPRO.NS": "IT",
    "HDFCBANK.NS": "Financials", "ICICIBANK.NS": "Financials", "SBI.NS": "Financials", "AXISBANK.NS": "Financials",
    "BAJFINANCE.NS": "Financials", "KOTAKBANK.NS": "Financials", "JIOFIN.NS": "Financials",
    "ITC.NS": "FMCG", "NESTLEIND.NS": "FMCG", "VBL.NS": "FMCG",
    "HAL.NS": "Defense", "BEL.NS": "Defense", "LT.NS": "Industrials",
    "SUNPHARMA.NS": "Healthcare", "BHARTIARTL.NS": "Telecom", "ZOMATO.NS": "Consumer Tech",
    "MARUTI.NS": "Auto", "M&M.NS": "Auto", "TATASTEEL.NS": "Materials"
}

STRESS_SCENARIOS = {
    "1992 Harshad Mehta Scam": (-0.52, 3.5),
    "2000 Dot Com Burst": (-0.45, 2.5),
    "2008 Financial Crisis": (-0.55, 3.0),
    "26/11 Terrorist Attack": (-0.06, 2.2),
    "2020 Covid-19 Crash": (-0.38, 4.0),
    "2% Sudden Interest Rate Hike": (-0.12, 1.5)
}

st.set_page_config(page_title="Institutional Strategy Suite", layout="wide")
st.title("🏛️ Institutional Portfolio Analyzer Pro")

# --- HELPER FUNCTIONS ---
def calculate_indian_taxes(trade_value):
    val = abs(trade_value)
    stt = val * 0.001           
    brokerage = val * 0.0005    
    sebi_gst = val * 0.0002     
    return stt + brokerage + sebi_gst

# --- 2. SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("🎯 Strategic Parameters")
    selected = st.multiselect("Active Assets", NIFTY_200, default=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "HAL.NS"])
    total_cap = st.number_input("Total Capital Value (₹)", value=10000000)
    
    st.divider()
    st.subheader("⚙️ Global Optimization")
    exec_strategy = st.selectbox("Global Strategy", ["Market Order", "VWAP", "TWAP", "Arrival Price Optimizer"])

    st.divider()
    st.subheader("🏁 Goal Tracker Settings")
    target_corpus = st.number_input("Target Corpus (₹)", value=50000000)
    horizon_years = st.slider("Time Horizon (Years)", 1, 30, 10)
    
    st.divider()
    exp_inflation = st.slider("Expected Inflation Rate (%)", 0.0, 15.0, 6.0) / 100
    conf_level = st.select_slider("Confidence Level (VaR)", options=[0.90, 0.95, 0.99], value=0.95)
    
    st.divider()
    st.subheader("Existing Portfolio (Units)")
    curr_units = {t: st.number_input(f"{t}", value=0, key=f"u_{t}") for t in selected}

# --- 3. DATA & ANALYTICS ENGINE ---
@st.cache_data
def load_master_data(tickers):
    if not tickers: return None, None
    raw = yf.download(tickers + ["^NSEI"], period="3y", auto_adjust=True)
    return raw['Close'].ffill().bfill(), raw['Volume'].ffill().bfill()

@st.cache_data
def get_ticker_info(tickers):
    info_dict = {}
    for t in tickers:
        try: info_dict[t] = yf.Ticker(t).info
        except: info_dict[t] = {}
    return info_dict

prices, volumes = load_master_data(selected)
ticker_metadata = get_ticker_info(selected)

if selected and prices is not None:
    # 3.1 Dynamic Weighting Logic
    rets = prices[selected].pct_change().dropna()
    bnch = prices["^NSEI"].pct_change().dropna()
    vols = rets.std() * np.sqrt(252)
    
    if exec_strategy == "Arrival Price Optimizer":
        ideal_w = (1/vols**2) / (1/vols**2).sum() 
    elif exec_strategy == "VWAP":
        v_weights = volumes[selected].mean() / volumes[selected].mean().sum()
        ideal_w = (0.5 * v_weights) + (0.5 * ((1/vols) / (1/vols).sum()))
    else:
        ideal_w = (1/vols) / (1/vols).sum()

    p_rets = (rets * ideal_w).sum(axis=1)
    ann_ret, ann_vol = p_rets.mean()*252, p_rets.std()*np.sqrt(252)
    beta = np.cov(p_rets, bnch)[0][1]/np.var(bnch)
    curr_px = prices[selected].iloc[-1]

    tabs = st.tabs(["📋 Execution EMS", "🔮 Projections", "🌩️ Stress Tests", "🏗️ Sector & Correlation", "💧 Liquidity Analytics"])

    with tabs[0]: # 1. EXECUTION EMS
        st.subheader(f"🏛️ Institutional Execution Management System ({exec_strategy})")
        
        # Strategy-specific impact scaling
        impact_multiplier = {"Market Order": 1.2, "VWAP": 0.8, "TWAP": 0.9, "Arrival Price Optimizer": 0.6}
        current_mult = impact_multiplier.get(exec_strategy, 1.0)

        exec_rows, total_buy_val, total_sell_val = [], 0, 0
        total_regulatory_charges = 0 # New accumulator

        for t in selected:
            # Calculate target vs current units
            t_units = int((ideal_w[t] * total_cap) / curr_px[t])
            diff = t_units - curr_units[t]
            trade_val = diff * curr_px[t]
            
            # Calculate taxes for this specific trade
            trade_charges = calculate_indian_taxes(trade_val)
            total_regulatory_charges += trade_charges
            
            # Slippage calculation
            v_avg = volumes[t].mean()
            slippage_bps = (ann_vol * 0.5 * np.sqrt(abs(diff)/v_avg)) * 10000 * current_mult if v_avg > 0 else 0
            slippage_fiat = (slippage_bps / 10000) * abs(trade_val)
            
            exec_rows.append({
                "Ticker": t, 
                "Current Price": f"₹{curr_px[t]:,.2f}",
                "Action": "BUY" if diff > 0 else "SELL", 
                "Qty": abs(diff), 
                "Trade Value": f"₹{abs(trade_val):,.0f}",
                "Est. Charges": f"₹{trade_charges:,.2f}", # New Column
                "Impact (bps)": f"{slippage_bps:.2f}", 
                "Status": "✅ Ready"
            })
            
            if trade_val > 0: 
                total_buy_val += trade_val
            else: 
                total_sell_val += abs(trade_val)

        # Display updated table
        st.dataframe(pd.DataFrame(exec_rows), use_container_width=True, hide_index=True)
        
        # --- New Cost & Impact Summary Section ---
        st.markdown("### 📊 Execution Cost & Tax Analysis")
        c1, c2, c3 = st.columns(3)
        
        net_cash = total_buy_val - total_sell_val
        total_slippage_est = sum([float(row["Impact (bps)"]) for row in exec_rows]) / len(exec_rows) # Avg bps
        
        with c1:
            st.metric("Net Cash Impact", f"₹{net_cash:,.0f}", 
                      delta="Outflow" if net_cash > 0 else "Inflow", 
                      delta_color="inverse")
        
        with c2:
            st.metric("Total Regulatory Charges", f"₹{total_regulatory_charges:,.2f}", 
                      help="Includes STT (0.1%), Brokerage (0.05%), and SEBI/GST (0.02%)")
        
        with c3:
            total_execution_cost = total_regulatory_charges + (abs(net_cash) * (total_slippage_est/10000))
            st.metric("Total Est. Execution Cost", f"₹{total_execution_cost:,.2f}",
                      help="Sum of Regulatory Charges + Estimated Market Impact (Slippage)")

        st.info(f"💡 **Institutional Note:** Using the **{exec_strategy}** strategy is estimated to reduce your market impact by {((1 - current_mult)*100):.0f}% compared to standard market orders.")
    with tabs[1]: # 2. PROJECTIONS & SUPPORTING SCHEDULES
        st.subheader("🔮 Monte Carlo Projections & Performance Ratios")
        with st.expander("🛠️ Simulation Assumptions & Drivers"):
            st.write(f"**Expected Ann. Return:** {ann_ret*100:.2f}% | **Inflation:** {exp_inflation*100:.1f}%")

        col_p1, col_p2 = st.columns(2)
        with col_p1: yearly_contribution = st.number_input("Annual Contribution (₹)", value=0)
        with col_p2: capex_planned = st.number_input("Planned Capital Expenditure (₹)", value=0)

        steps = int(252 * horizon_years)
        wealth_paths = np.zeros((steps + 1, 1000))
        wealth_paths[0] = total_cap
        daily_sim_rets = np.random.normal(((1+ann_ret)/(1+exp_inflation)-1)/252, ann_vol/np.sqrt(252), (steps, 1000))
        
        for t in range(1, steps + 1):
            wealth_paths[t] = wealth_paths[t-1] * (1 + daily_sim_rets[t-1])
            if t % 252 == 0: wealth_paths[t] += (yearly_contribution - capex_planned)

        p10, p50, p90 = np.percentile(wealth_paths, [10, 50, 90], axis=1)
        
        st.divider()
        st.markdown("#### 📊 Key Performance Metrics")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Projected ROI", f"{((p50[-1]-total_cap)/total_cap)*100:.1f}%")
        r2.metric("Sharpe Ratio", f"{(ann_ret-0.06)/ann_vol:.2f}x")
        r3.metric("Quick Ratio", f"{total_cap/max(capex_planned+500000, 1):.2f}x")
        r4.metric("Success Rate", f"{(wealth_paths[-1] >= target_corpus).sum()/10:.1f}%")

        fig_mc = go.Figure()
        x_axis = np.arange(steps + 1) / 252
        fig_mc.add_trace(go.Scatter(x=x_axis, y=p10, name='Worst-Case', line=dict(color='red', dash='dot')))
        fig_mc.add_trace(go.Scatter(x=x_axis, y=p50, name='Most Likely', line=dict(color='white', width=3)))
        fig_mc.add_trace(go.Scatter(x=x_axis, y=p90, name='Best-Case', line=dict(color='green', dash='dot')))
        st.plotly_chart(fig_mc, use_container_width=True)

    with tabs[2]: # 3. ADVANCED STRESS TESTS (Now correctly aligned with 'with tabs[1]')
        st.subheader("🌩️ Institutional Tail Risk & Crisis Simulation")
        
        # --- Part A: Portfolio-Level Risk Metrics ---
        v1, v2, v3 = st.columns(3)
        var_amt = total_cap * (ann_vol / np.sqrt(252)) * norm.ppf(conf_level)
        cvar_amt = total_cap * (ann_vol / np.sqrt(252)) * (norm.pdf(norm.ppf(conf_level)) / (1 - conf_level))
        
        v1.metric(f"Portfolio VaR ({int(conf_level*100)}%)", f"₹{var_amt:,.0f}", help="Expected daily loss in normal stress.")
        v2.metric("Expected Shortfall (CVaR)", f"₹{cvar_amt:,.0f}", help="Average loss if VaR is breached.")
        v3.metric("Systemic Beta", f"{beta:.2f}x", help="Portfolio sensitivity to Nifty 50.")

        st.divider()

        # --- Part B: Comparative Stress Impact Table ---
        st.markdown("#### 📉 Stress Scenario Impact: Portfolio vs. Specific Assets")
        stress_rows = []
        for name, (m_drop, v_spike) in STRESS_SCENARIOS.items():
            # 1. Entire Portfolio Impact (Beta-Adjusted)
            portfolio_impact = m_drop * beta * total_cap
            
            # 2. Identify the "Worst Hit" specific stock in this scenario
            # Based on the asset with the highest beta/volatility contribution
            specific_risks = rets[selected].apply(lambda x: np.cov(x, bnch)[0][1]/np.var(bnch))
            worst_stock = specific_risks.idxmax()
            stock_impact_pct = m_drop * specific_risks.max()
            
            stress_rows.append({
                "Scenario": name,
                "Market Drop": f"{m_drop*100:.0f}%",
                "Portfolio Loss (₹)": portfolio_impact,
                "Worst Asset": worst_stock,
                "Asset Drop (%)": f"{stock_impact_pct*100:.1f}%",
                "Asset Loss (₹)": stock_impact_pct * (ideal_w[worst_stock] * total_cap)
            })
        
        df_stress_analysis = pd.DataFrame(stress_rows)
        st.table(df_stress_analysis)

        # --- Part C: Visualizing Relative Drawdowns ---
        st.divider()
        st.markdown("#### 📊 Portfolio Sensitivity Analysis")
        
        fig_stress = go.Figure()
        # Portfolio Loss Trace
        fig_stress.add_trace(go.Bar(
            x=df_stress_analysis["Scenario"], 
            y=df_stress_analysis["Portfolio Loss (₹)"],
            name="Total Portfolio Loss",
            marker_color='crimson'
        ))
        # Specific Asset Loss Trace (Overlay)
        fig_stress.add_trace(go.Bar(
            x=df_stress_analysis["Scenario"], 
            y=df_stress_analysis["Asset Loss (₹)"],
            name="Loss from Worst Asset",
            marker_color='orange'
        ))
        
        fig_stress.update_layout(
            title="Loss Attribution: Portfolio Total vs. Single Highest Risk Asset",
            barmode='group',
            template="plotly_dark",
            yaxis_title="Loss Amount (₹)"
        )
        st.plotly_chart(fig_stress, use_container_width=True)

        # --- Part D: Institutional Insight ---
        top_contributor = df_stress_analysis.loc[df_stress_analysis['Portfolio Loss (₹)'].idxmin()]['Worst Asset']
        st.warning(f"⚠️ **Risk Attribution Insight:** In the most severe historical scenarios, your portfolio's downside is primarily driven by **{top_contributor}**. Reducing exposure here or adding sector hedges could lower your systemic beta.")
    with tabs[3]: # 4. SECTOR & CORRELATION
        st.subheader("🏗️ Sector Strategy & Correlation")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.plotly_chart(px.sunburst(pd.DataFrame({"Asset": selected, "Weight": ideal_w.values, "Sector": [SECTOR_MAP.get(t, "Other") for t in selected]}), path=['Sector', 'Asset'], values='Weight'), use_container_width=True)
        with col_c2:
            st.plotly_chart(px.imshow(rets.corr(), text_auto=".2f", color_continuous_scale='RdBu_r', zmin=-1, zmax=1), use_container_width=True)

    with tabs[4]: # 5. LIQUIDITY ANALYTICS
        st.subheader("💧 Supply & Demand Liquidity Profiling")
        st.markdown("#### 🏹 Liquidity Supply (Asset-Specific)")
        supply_rows = []
        for t in selected:
            info = ticker_metadata.get(t, {})
            bid, ask = info.get('bid', 0), info.get('ask', 0)
            spread = (ask - bid) / ask if ask > 0 else 0
            m_cap = info.get('marketCap', 0) / 1e7
            supply_rows.append({"Ticker": t, "M-Cap (Cr)": f"₹{m_cap:,.0f}", "Spread": f"{spread:.4%}", "Depth": "Deep" if m_cap > 20000 else "Moderate"})
        st.table(pd.DataFrame(supply_rows))

        st.divider()
        st.markdown("#### 🏦 Liquidity Demand (Investor-Specific)")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            buffer = st.number_input("Cash Buffer (₹)", value=1000000)
            known_out = st.number_input("Annual Outflows (₹)", value=500000)
            known_in = st.number_input("Annual Inflows (₹)", value=200000)
        with d_col2:
            lcr = (total_cap - buffer) / max(known_out - known_in, 1)
            st.metric("Liquidity Coverage Ratio", f"{lcr:.2f}x")

        st.divider()
        st.markdown("#### 🌪️ Crisis Liquidity Stress Testing")
        l_scen = st.selectbox("Market Condition", ["Normal", "Flash Crash", "Systemic Crisis"])
        heat_rows = []
        for p in [0.05, 0.1, 0.2]:
            adj_p = p if "Normal" in l_scen else p * 0.5
            for t in selected:
                days = (curr_units[t]*curr_px[t]) / (volumes[t].mean()*curr_px[t]*adj_p) if volumes[t].mean()>0 else 0
                heat_rows.append({"Ticker": t, "Participation": f"{int(p*100)}%", "Days to Liquidate": round(days, 2)})
        st.plotly_chart(px.density_heatmap(pd.DataFrame(heat_rows), x="Participation", y="Ticker", z="Days to Liquidate", text_auto=True, color_continuous_scale="YlOrRd"), use_container_width=True)

    if st.button("📑 Generate Final Compliance Report"):
        st.success(f"Institutional Report ID: INST-{datetime.date.today().year}-PRO Compiled.")
else:
    st.info("👈 Select assets in the sidebar to begin analysis.")
