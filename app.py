import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
from datetime import datetime
from dateutil import parser
import warnings
from pathlib import Path

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set Plotly to light theme
pio.templates.default = "plotly_white"

# Page configuration
st.set_page_config(
    page_title="Budget vs Actuals Copilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Global CSS for typography and styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@600;700&family=Roboto:wght@300;400;500;700&display=swap');

html, body, [class*="css"] { 
    font-family: 'Roboto', system-ui, -apple-system, sans-serif; 
    color: #111; 
    background: #fff; 
}

h1, h2, h3, h4 { 
    font-family: 'Montserrat', system-ui, -apple-system, sans-serif; 
    letter-spacing: 0.2px; 
}

.section { 
    margin: 16px 0 8px 0; 
}

.subtle { 
    color:#555; 
    font-size:0.95rem; 
}

.divider { 
    height:1px; 
    background:#E5E7EB; 
    margin:16px 0; 
}

.card { 
    background:#F6F8FA; 
    border:1px solid #E5E7EB; 
    border-radius:12px; 
    padding:16px; 
}

.kpi { 
    display:flex; 
    flex-direction:column; 
    gap:6px; 
}

.kpi-title { 
    font-size:0.9rem; 
    color:#444; 
}

.kpi-value { 
    font-size:2rem; 
    font-weight:700; 
    color:#111; 
    line-height:1.1; 
}

.kpi-delta { 
    display:inline-block; 
    font-size:0.85rem; 
    font-weight:600; 
    padding:4px 8px; 
    border-radius:999px; 
    background:#E8F5E9; 
    color:#1B5E20; 
    border:1px solid #C8E6C9; 
}

.kpi-delta.negative { 
    background:#FEE2E2; 
    color:#7F1D1D; 
    border:1px solid #FECACA; 
}

.kpi-caption { 
    font-size:0.9rem; 
    color:#666; 
}

.status-pill { 
    background:#EEF2FF; 
    color:#1F3A8A; 
    border:1px solid #E0E7FF; 
    padding:10px 12px; 
    border-radius:10px; 
}

.muted { 
    color:#6B7280; 
}
</style>
""", unsafe_allow_html=True)

def load_data(file_uploader, fallback_path):
    """Load data from uploader or fallback to sample files"""
    if file_uploader is not None:
        try:
            return pd.read_csv(file_uploader)
        except Exception as e:
            st.warning(f"Error reading uploaded file: {e}. Falling back to sample data.")
            return pd.read_csv(fallback_path)
    else:
        try:
            return pd.read_csv(fallback_path)
        except Exception as e:
            st.error(f"Could not load sample data from {fallback_path}: {e}")
            return None

def coerce_dates(df):
    """Coerce Month column to first day of month"""
    try:
        if 'Month' in df.columns:
            df['Month'] = pd.to_datetime(df['Month']).dt.to_period('M').dt.start_time
        return df
    except Exception as e:
        st.warning(f"Could not parse dates in Month column: {e}")
        return df

def apply_sign_and_bucket(budget_df, actuals_df, mapping_df):
    """Apply account mapping and sign logic to budget and actuals data"""
    try:
        # Merge with mapping
        budget_mapped = budget_df.merge(mapping_df, on=['Account', 'AccountName'], how='left')
        actuals_mapped = actuals_df.merge(mapping_df, on=['Account', 'AccountName'], how='left')
        
        # Apply sign to amounts
        budget_mapped['Amount'] = budget_mapped['Amount'] * budget_mapped['Sign']
        actuals_mapped['Amount'] = actuals_mapped['Amount'] * actuals_mapped['Sign']
        
        return budget_mapped, actuals_mapped
    except Exception as e:
        st.error(f"Error applying mapping: {e}")
        return None, None

def compute_bva(budget_df, actuals_df):
    """Compute Budget vs Actuals analysis"""
    try:
        # Group by dimensions and aggregate
        groupers = ['Month', 'Department', 'Account', 'AccountName', 'Bucket']
        budget_agg = budget_df.groupby(groupers)['Amount'].sum().reset_index()
        actuals_agg = actuals_df.groupby(groupers)['Amount'].sum().reset_index()
        
        # Merge budget and actuals
        bva_df = budget_agg.merge(actuals_agg, on=groupers, suffixes=('_budget', '_actuals'))
        
        # Calculate variance metrics
        bva_df['Variance'] = bva_df['Amount_actuals'] - bva_df['Amount_budget']
        bva_df['VarPct'] = np.where(
            bva_df['Amount_budget'] != 0,
            (bva_df['Variance'] / bva_df['Amount_budget']) * 100,
            np.nan
        )
        
        # Rename columns for clarity
        bva_df = bva_df.rename(columns={
            'Amount_budget': 'Budget',
            'Amount_actuals': 'Actuals'
        })
        
        return bva_df
    except Exception as e:
        st.error(f"Error computing BVA: {e}")
        return None

def compute_kpis(bva_df):
    """Calculate key performance indicators"""
    try:
        # Revenue (positive amounts)
        revenue_budget = bva_df[bva_df['Bucket'] == 'Revenue']['Budget'].sum()
        revenue_actuals = bva_df[bva_df['Bucket'] == 'Revenue']['Actuals'].sum()
        revenue_variance = revenue_actuals - revenue_budget
        
        # Opex (negative amounts, but display as positive)
        opex_budget = abs(bva_df[bva_df['Bucket'] == 'Opex']['Budget'].sum())
        opex_actuals = abs(bva_df[bva_df['Bucket'] == 'Opex']['Actuals'].sum())
        opex_variance = opex_actuals - opex_budget
        
        # COGS (negative amounts)
        cogs_budget = abs(bva_df[bva_df['Bucket'] == 'COGS']['Budget'].sum())
        cogs_actuals = abs(bva_df[bva_df['Bucket'] == 'COGS']['Actuals'].sum())
        cogs_variance = cogs_actuals - cogs_budget
        
        # Gross Profit
        gross_profit_budget = revenue_budget - cogs_budget
        gross_profit_actuals = revenue_actuals - cogs_actuals
        gross_profit_variance = gross_profit_actuals - gross_profit_budget
        
        return {
            'revenue': {'budget': revenue_budget, 'actuals': revenue_actuals, 'variance': revenue_variance},
            'opex': {'budget': opex_budget, 'actuals': opex_actuals, 'variance': opex_variance},
            'gross_profit': {'budget': gross_profit_budget, 'actuals': gross_profit_actuals, 'variance': gross_profit_variance}
        }
    except Exception as e:
        st.error(f"Error calculating KPIs: {e}")
        return None

def top_variances_df(bva_df, n=10):
    """Get top N variances by absolute value using safe pandas patterns"""
    try:
        # Use reindex on abs().nlargest() to avoid key parameter issues
        return bva_df.reindex(bva_df['Variance'].abs().nlargest(n).index)
    except Exception as e:
        st.warning(f"Error getting top variances: {e}")
        return bva_df.head(n)

def detect_anomalies(bva_df, contamination=0.06):
    """Detect anomalies using IsolationForest or fallback to z-score"""
    try:
        from sklearn.ensemble import IsolationForest
        
        # Group by Department and Account for anomaly detection
        anomaly_results = []
        
        for (dept, account), group in bva_df.groupby(['Department', 'Account']):
            if len(group) < 6:  # Need at least 6 points for modeling
                continue
                
            try:
                # Prepare features for anomaly detection
                features = group[['Actuals', 'Budget', 'Variance']].fillna(0)
                
                # Fit IsolationForest
                iso_forest = IsolationForest(contamination=contamination, random_state=42)
                iso_forest.fit(features)
                
                # Predict anomalies
                predictions = iso_forest.predict(features)
                anomaly_indices = np.where(predictions == -1)[0]
                
                for idx in anomaly_indices:
                    anomaly_results.append({
                        'Month': group.iloc[idx]['Month'],
                        'Department': dept,
                        'Account': account,
                        'AccountName': group.iloc[idx]['AccountName'],
                        'Variance': group.iloc[idx]['Variance'],
                        'Method': 'IsolationForest'
                    })
                    
            except Exception as e:
                # Fallback to z-score method
                variance_values = group['Variance'].dropna()
                if len(variance_values) >= 3:
                    median_val = variance_values.median()
                    mad = np.median(np.abs(variance_values - median_val))
                    
                    if mad > 0:
                        z_scores = np.abs((variance_values - median_val) / mad)
                        anomaly_indices = np.where(z_scores >= 3)[0]
                        
                        for idx in anomaly_indices:
                            anomaly_results.append({
                                'Month': group.iloc[idx]['Month'],
                                'Department': dept,
                                'Account': account,
                                'AccountName': group.iloc[idx]['AccountName'],
                                'Variance': group.iloc[idx]['Variance'],
                                'Method': 'Z-Score'
                            })
        
        return pd.DataFrame(anomaly_results) if anomaly_results else pd.DataFrame()
        
    except ImportError:
        st.warning("scikit-learn not available. Using z-score fallback method.")
        return detect_anomalies_zscore(bva_df)
    except Exception as e:
        st.warning(f"Anomaly detection failed: {e}. Using z-score fallback.")
        return detect_anomalies_zscore(bva_df)

def detect_anomalies_zscore(bva_df):
    """Fallback anomaly detection using z-score method"""
    try:
        anomaly_results = []
        
        for (dept, account), group in bva_df.groupby(['Department', 'Account']):
            variance_values = group['Variance'].dropna()
            if len(variance_values) >= 3:
                median_val = variance_values.median()
                mad = np.median(np.abs(variance_values - median_val))
                
                if mad > 0:
                    z_scores = np.abs((variance_values - median_val) / mad)
                    anomaly_indices = np.where(z_scores >= 3)[0]
                    
                    for idx in anomaly_indices:
                        anomaly_results.append({
                            'Month': group.iloc[idx]['Month'],
                            'Department': dept,
                            'Account': account,
                            'AccountName': group.iloc[idx]['AccountName'],
                            'Variance': group.iloc[idx]['Variance'],
                            'Method': 'Z-Score'
                        })
        
        return pd.DataFrame(anomaly_results) if anomaly_results else pd.DataFrame()
        
    except Exception as e:
        st.error(f"Z-score anomaly detection failed: {e}")
        return pd.DataFrame()

def render_hero():
    """Render the hero section"""
    st.title("Budget vs Actuals Copilot")
    st.markdown("Upload budget and actuals to view KPIs, variances, anomalies, and a summary.")
    st.markdown('<div class="muted">Upload → KPIs → Variances → Anomalies → Download</div>', unsafe_allow_html=True)

def render_upload_status(budget_file, actuals_file, mapping_file):
    """Render upload status section"""
    st.markdown("### Data Status")
    
    if budget_file and actuals_file and mapping_file:
        msg = "Using uploaded files"
    else:
        msg = "Using sample files from ./data/ directory"
    
    st.markdown(f'<div class="card status-pill">{msg}</div>', unsafe_allow_html=True)

def render_kpi(title, value_str, delta_str, caption, is_negative=False):
    """Render a single KPI card"""
    delta_class = "kpi-delta negative" if is_negative else "kpi-delta"
    
    st.markdown(f"""
    <div class="card kpi">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value_str}</div>
        <div class="{delta_class}">{delta_str}</div>
        <div class="kpi-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)

def render_kpis(kpis):
    """Render the KPI section"""
    if not kpis:
        return
    
    st.markdown("### Key Performance Indicators")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        render_kpi(
            "Revenue (Act)",
            f"${kpis['revenue']['actuals']:,.0f}",
            f"${kpis['revenue']['variance']:,.0f}",
            f"Budget: ${kpis['revenue']['budget']:,.0f}",
            kpis['revenue']['variance'] < 0
        )
    
    with col2:
        render_kpi(
            "Opex (Act)",
            f"${kpis['opex']['actuals']:,.0f}",
            f"${kpis['opex']['variance']:,.0f}",
            f"Budget: ${kpis['opex']['budget']:,.0f}",
            kpis['opex']['variance'] < 0
        )
    
    with col3:
        render_kpi(
            "Gross Profit (Act)",
            f"${kpis['gross_profit']['actuals']:,.0f}",
            f"${kpis['gross_profit']['variance']:,.0f}",
            f"Budget: ${kpis['gross_profit']['budget']:,.0f}",
            kpis['gross_profit']['variance'] < 0
        )

def render_variance_section(filtered_bva):
    """Render variance analysis section"""
    st.markdown("### Variance Analysis")
    st.markdown('<div class="subtle">Top variances and detailed table.</div>', unsafe_allow_html=True)
    
    # Top variances chart
    if not filtered_bva.empty:
        top_variance_chart = top_variances_df(filtered_bva, 10)
        
        fig = px.bar(
            top_variance_chart,
            x='AccountName',
            y='Variance',
            color='Variance',
            title="Top 10 Absolute Variances by Account",
            color_continuous_scale='RdBu',
            hover_data=['Department', 'Budget', 'Actuals', 'VarPct']
        )
        fig.update_layout(
            xaxis_tickangle=-45,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(color='#111111'),
            xaxis=dict(tickfont=dict(color='#111111')),
            yaxis=dict(tickfont=dict(color='#111111'))
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed table
    st.markdown("**Detailed Analysis**")
    
    if not filtered_bva.empty:
        # Format the table for display
        display_df = filtered_bva.copy()
        display_df['Month'] = display_df['Month'].dt.strftime('%Y-%m')
        display_df['Budget'] = display_df['Budget'].apply(lambda x: f"${x:,.0f}")
        display_df['Actuals'] = display_df['Actuals'].apply(lambda x: f"${x:,.0f}")
        display_df['Variance'] = display_df['Variance'].apply(lambda x: f"${x:,.0f}")
        display_df['VarPct'] = display_df['VarPct'].apply(lambda x: f"{x:.1f}%" if pd.notna(x) else "")
        
        st.dataframe(display_df, use_container_width=True, height=420)
        
        # Download button
        csv = filtered_bva.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="variance_analysis.csv",
            mime="text/csv"
        )

def render_anomalies_section(anomalies_df):
    """Render anomalies section"""
    st.markdown("### Anomalies")
    st.markdown('<div class="subtle">Anomalies are statistical outliers; review context before acting.</div>', unsafe_allow_html=True)
    
    if not anomalies_df.empty:
        st.warning(f"Found {len(anomalies_df)} potential anomalies")
        
        # Display anomalies table
        anomaly_display = anomalies_df.copy()
        anomaly_display['Month'] = anomaly_display['Month'].dt.strftime('%Y-%m')
        anomaly_display['Variance'] = anomaly_display['Variance'].apply(lambda x: f"${x:,.0f}")
        
        st.dataframe(anomaly_display, use_container_width=True)
    else:
        st.markdown('<div class="card" style="background:#E8F5E9; border-color:#C8E6C9; color:#1B5E20;">No statistical anomalies detected at the current sensitivity.</div>', unsafe_allow_html=True)

def render_narrative(bva_df, anomalies_df):
    """Render narrative section with readable sentences"""
    st.markdown("### Summary")
    
    try:
        # Top drivers by absolute variance
        top_variance = bva_df.iloc[bva_df['Variance'].abs().argsort()[-5:]]
        if not top_variance.empty:
            st.markdown("**Top variance drivers:**")
            for _, row in top_variance.iterrows():
                month_str = row['Month'].strftime('%Y-%m') if pd.notna(row['Month']) else 'Unknown'
                variance_text = f"${row['Variance']:,.0f}"
                if pd.notna(row['VarPct']):
                    variance_text += f" ({row['VarPct']:.1f}%)"
                
                st.markdown(f"{row['AccountName']} variance in {row['Department']} ({month_str}): {variance_text}")
        
        # Anomalies summary
        if not anomalies_df.empty:
            st.markdown("**Flagged anomalies:**")
            top_anomalies = anomalies_df.iloc[anomalies_df['Variance'].abs().argsort()[-5:]]
            for _, row in top_anomalies.iterrows():
                month_str = row['Month'].strftime('%Y-%m') if pd.notna(row['Month']) else 'Unknown'
                st.markdown(f"{row['AccountName']} in {row['Department']} ({month_str}): ${row['Variance']:,.0f}")
        
    except Exception as e:
        st.error(f"Error generating narrative: {e}")

def render_footer():
    """Render the footer"""
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown("Budget vs Actuals Copilot • " + datetime.now().strftime("%Y-%m-%d"))

def main():
    # Hero section
    render_hero()
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Sidebar configuration
    st.sidebar.markdown("### Configuration")
    
    # Data requirements expander
    with st.sidebar.expander("Data Requirements", expanded=True):
        st.markdown("""
        **Budget CSV & Actuals CSV:**
        - Month: YYYY-MM or date; auto-normalized to month start
        - Department: Text identifier
        - Account: Numeric code
        - AccountName: Text description
        - Amount: Positive numeric values
        
        **Account Mapping CSV:**
        - Account: Numeric code (must match budget/actuals)
        - AccountName: Text description (must match budget/actuals)
        - Bucket: Revenue, COGS, or Opex
        - Sign: +1 for revenue, -1 for expenses
        """)
    
    # File uploads
    st.sidebar.markdown("**Data Upload**")
    budget_file = st.sidebar.file_uploader(
        "Budget CSV (required fields: Month, Department, Account, AccountName, Amount)", 
        type=['csv'],
        help="Upload budget data with the required columns"
    )
    actuals_file = st.sidebar.file_uploader(
        "Actuals CSV (required fields: Month, Department, Account, AccountName, Amount)", 
        type=['csv'],
        help="Upload actuals data with the required columns"
    )
    mapping_file = st.sidebar.file_uploader(
        "Account Mapping CSV (required fields: Account, AccountName, Bucket, Sign)", 
        type=['csv'],
        help="Upload account mapping with Bucket (Revenue|COGS|Opex) and Sign (+1|-1)"
    )
    
    # Anomaly detection sensitivity
    st.sidebar.markdown("**Anomaly Detection**")
    contamination = st.sidebar.slider("Sensitivity", min_value=0.01, max_value=0.20, value=0.06, step=0.01, help="Higher = more anomalies detected")
    
    # Load data with fallback to sample files
    data_path = Path("Data")
    
    budget_df = load_data(budget_file, data_path / "budget_sample.csv")
    actuals_df = load_data(actuals_file, data_path / "actuals_sample.csv")
    mapping_df = load_data(mapping_file, data_path / "account_mapping.csv")
    
    if budget_df is None or actuals_df is None or mapping_df is None:
        st.error("Unable to load required data files. Please check your data directory.")
        return
    
    # Apply date parsing
    budget_df = coerce_dates(budget_df)
    actuals_df = coerce_dates(actuals_df)
    
    # Apply mapping and sign logic
    budget_mapped, actuals_mapped = apply_sign_and_bucket(budget_df, actuals_df, mapping_df)
    if budget_mapped is None or actuals_mapped is None:
        return
    
    # Compute BVA
    bva_df = compute_bva(budget_mapped, actuals_mapped)
    if bva_df is None:
        return
    
    # Filters
    st.sidebar.markdown("**Filters**")
    
    available_months = sorted(bva_df['Month'].dropna().unique())
    selected_months = st.sidebar.multiselect(
        "Select Months",
        options=available_months,
        default=available_months[-1:] if available_months else [],
        format_func=lambda x: x.strftime('%Y-%m') if pd.notna(x) else 'Unknown'
    )
    
    available_departments = sorted(bva_df['Department'].unique())
    selected_departments = st.sidebar.multiselect(
        "Select Departments",
        options=available_departments,
        default=available_departments
    )
    
    # Apply filters
    if selected_months and selected_departments:
        filtered_bva = bva_df[
            (bva_df['Month'].isin(selected_months)) &
            (bva_df['Department'].isin(selected_departments))
        ]
    else:
        filtered_bva = bva_df
    
    # Render sections
    render_upload_status(budget_file, actuals_file, mapping_file)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Calculate and render KPIs
    kpis = compute_kpis(filtered_bva)
    render_kpis(kpis)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Render variance section
    render_variance_section(filtered_bva)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Anomaly detection and rendering
    anomalies_df = detect_anomalies(filtered_bva, contamination)
    render_anomalies_section(anomalies_df)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Narrative
    render_narrative(filtered_bva, anomalies_df)
    
    # Footer
    render_footer()

if __name__ == "__main__":
    main()
