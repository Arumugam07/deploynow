#!/usr/bin/env python3
"""
Enhanced Streamlit app: Noise Monitoring System with visualizations and analytics.

New Features:
- Time-series charts and comparisons
- Real-time dashboard view
- Heatmap visualization
- Statistical analysis and trends
- Alert highlighting
- Data quality metrics
"""

import os
import io
from datetime import date, timedelta, datetime

import pandas as pd
import streamlit as st
from supabase import create_client
from dotenv import load_dotenv
import plotly.express as px
import plotly.graph_objects as go

# Map location IDs → friendly names for column display
LOCATION_ID_TO_NAME = {
    "15490": "Singapore Sports School",
    "16034": "BLK 120 Serangoon North Ave 1",
    "16041": "BLK 838 Hougang Central",
    "14542": "BLK 558 Jurong West Street 42",
    "15725": "Jurong Safra, Block C",
    "16032": "AMA KENG SITE",
    "16045": "BLK 19 Balam Road",
    "15820": "Norcom II Tower 4",
    "15821": "Blk 444 Choa Chu Kang Avenue 4",
    "15999": "BLK 654B Punggol Drive",
    "16026": "BLK 132B Tengah Garden Avenue",
    "16004": "BLK 206A Punggol Place",
    "16005": "Woodlands 11",
}

# Noise level categories
NOISE_CATEGORIES = {
    "Quiet": (0, 50),
    "Moderate": (50, 70),
    "Loud": (70, 85),
    "Very Loud": (85, 100),
    "Extremely Loud": (100, float('inf'))
}

DEFAULT_VIEW = os.getenv("SUPABASE_WIDE_VIEW", "wide_view_mv")
PAGE_SIZE = 200


def get_client():
    """Create Supabase client from env or Streamlit secrets."""
    load_dotenv()

    url = os.getenv("SUPABASE_URL") or st.secrets.get("SUPABASE_URL")
    key = os.getenv("SUPABASE_ANON_KEY") or st.secrets.get("SUPABASE_ANON_KEY")

    if not url or not key:
        raise RuntimeError(
            "SUPABASE_URL or SUPABASE_ANON_KEY not set. "
            "Set them as environment variables or in .streamlit/secrets.toml."
        )

    return create_client(url, key)


def fetch_page(page: int, page_size: int, start_date=None, end_date=None) -> pd.DataFrame:
    """Fetch data with pagination and optional date filtering."""
    supabase = get_client()
    offset = page * page_size

    try:
        query = supabase.table(DEFAULT_VIEW).select("*")
        
        if start_date:
            query = query.gte("Date", str(start_date))
        if end_date:
            query = query.lte("Date", str(end_date))
        
        query = query.order("Date").order("Time").range(offset, offset + page_size - 1)
        
        resp = query.execute()
        df = pd.DataFrame(resp.data or [])
        
        return df
        
    except Exception as e:
        st.error(f"Error fetching from {DEFAULT_VIEW}: {e}")
        try:
            resp = supabase.table(DEFAULT_VIEW).select("*").limit(page_size).execute()
            df = pd.DataFrame(resp.data or [])
            return df
        except Exception as e2:
            st.error(f"Fallback also failed: {e2}")
            return pd.DataFrame()


def fetch_latest_readings() -> pd.DataFrame:
    """Fetch the most recent reading for each location."""
    supabase = get_client()
    try:
        # Get the most recent readings (last page)
        resp = supabase.table(DEFAULT_VIEW).select("*").order("Date", desc=True).order("Time", desc=True).limit(1).execute()
        return pd.DataFrame(resp.data or [])
    except Exception as e:
        st.error(f"Error fetching latest readings: {e}")
        return pd.DataFrame()


def filter_frame(df: pd.DataFrame, start_date, end_date, location_ids, vmin, vmax):
    if df.empty:
        return df

    df = df.copy()

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"]).dt.date

    if start_date is not None and end_date is not None:
        df = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)]

    id_cols = [c for c in df.columns if c not in ("Date", "Time")]
    keep_ids = [lid for lid in id_cols if lid in location_ids]

    if keep_ids:
        df = df[["Date", "Time"] + keep_ids]
    else:
        df = df[["Date", "Time"]]

    for col in keep_ids:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if keep_ids and (vmin is not None or vmax is not None):
        for col in keep_ids:
            if vmin is not None:
                df = df[(df[col].isna()) | (df[col] >= vmin)]
            if vmax is not None:
                df = df[(df[col].isna()) | (df[col] <= vmax)]

    rename = {lid: LOCATION_ID_TO_NAME.get(lid, lid) for lid in keep_ids}
    return df.rename(columns=rename)


def get_noise_category(value):
    """Categorize noise level."""
    if pd.isna(value):
        return "N/A"
    for category, (min_val, max_val) in NOISE_CATEGORIES.items():
        if min_val <= value < max_val:
            return category
    return "Unknown"


def get_noise_color(value):
    """Get color for noise level."""
    if pd.isna(value):
        return "#999999"
    if value < 50:
        return "#28a745"  # Green
    elif value < 70:
        return "#ffc107"  # Yellow
    elif value < 85:
        return "#fd7e14"  # Orange
    else:
        return "#dc3545"  # Red


def create_time_series_chart(df: pd.DataFrame, selected_locations: list):
    """Create time series chart for selected locations."""
    if df.empty or not selected_locations:
        return None
    
    df_copy = df.copy()
    if "Date" in df_copy.columns and "Time" in df_copy.columns:
        df_copy["DateTime"] = pd.to_datetime(df_copy["Date"].astype(str) + " " + df_copy["Time"].astype(str))
    else:
        return None
    
    fig = go.Figure()
    
    for loc in selected_locations:
        if loc in df_copy.columns:
            fig.add_trace(go.Scatter(
                x=df_copy["DateTime"],
                y=df_copy[loc],
                mode='lines+markers',
                name=loc,
                line=dict(width=2),
                marker=dict(size=4)
            ))
    
    fig.update_layout(
        title="Noise Levels Over Time",
        xaxis_title="Date & Time",
        yaxis_title="Noise Level (dB)",
        hovermode='x unified',
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig


def create_heatmap(df: pd.DataFrame, selected_locations: list):
    """Create heatmap of noise levels."""
    if df.empty or not selected_locations:
        return None
    
    df_copy = df.copy()
    
    # Prepare data for heatmap
    heatmap_data = []
    for loc in selected_locations:
        if loc in df_copy.columns:
            heatmap_data.append(df_copy[loc].values)
    
    if not heatmap_data:
        return None
    
    # Create time labels
    time_labels = []
    if "Date" in df_copy.columns and "Time" in df_copy.columns:
        time_labels = [f"{d} {t}" for d, t in zip(df_copy["Date"], df_copy["Time"])]
    else:
        time_labels = list(range(len(df_copy)))
    
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data,
        x=time_labels,
        y=selected_locations,
        colorscale='RdYlGn_r',
        colorbar=dict(title="dB"),
    ))
    
    fig.update_layout(
        title="Noise Level Heatmap",
        xaxis_title="Time",
        yaxis_title="Location",
        height=400,
    )
    
    return fig


def create_distribution_chart(df: pd.DataFrame, selected_locations: list):
    """Create distribution chart showing noise level distribution."""
    if df.empty or not selected_locations:
        return None
    
    fig = go.Figure()
    
    for loc in selected_locations:
        if loc in df.columns:
            values = df[loc].dropna()
            if not values.empty:
                fig.add_trace(go.Box(
                    y=values,
                    name=loc,
                    boxmean='sd'
                ))
    
    fig.update_layout(
        title="Noise Level Distribution by Location",
        yaxis_title="Noise Level (dB)",
        height=400,
        showlegend=True
    )
    
    return fig


def create_hourly_pattern(df: pd.DataFrame, selected_locations: list):
    """Analyze hourly patterns."""
    if df.empty or not selected_locations or "Time" not in df.columns:
        return None
    
    df_copy = df.copy()
    df_copy["Hour"] = pd.to_datetime(df_copy["Time"].astype(str)).dt.hour
    
    hourly_data = []
    for loc in selected_locations:
        if loc in df_copy.columns:
            hourly_avg = df_copy.groupby("Hour")[loc].mean()
            hourly_data.append(go.Scatter(
                x=hourly_avg.index,
                y=hourly_avg.values,
                mode='lines+markers',
                name=loc
            ))
    
    if not hourly_data:
        return None
    
    fig = go.Figure(data=hourly_data)
    fig.update_layout(
        title="Average Noise Levels by Hour of Day",
        xaxis_title="Hour",
        yaxis_title="Average Noise Level (dB)",
        height=400,
        xaxis=dict(tickmode='linear', dtick=1)
    )
    
    return fig


def login_gate() -> bool:
    st.sidebar.header("🔐 Authentication")
    user = st.sidebar.text_input("Username", placeholder="Enter username")
    pwd = st.sidebar.text_input("Password", type="password", placeholder="Enter password")

    if st.sidebar.button("Sign in", type="primary", use_container_width=True):
        valid_user = (
            os.getenv("APP_USERNAME")
            or st.secrets.get("APP_USERNAME")
            or "admin"
        )
        valid_pwd = (
            os.getenv("APP_PASSWORD")
            or st.secrets.get("APP_PASSWORD")
            or "changeme"
        )

        if user == valid_user and pwd == valid_pwd:
            st.session_state["auth"] = True
            st.sidebar.success("✅ Login successful!")
            st.rerun()
        else:
            st.sidebar.error("❌ Invalid credentials")
            return False

    return st.session_state.get("auth", False)


def main():
    st.set_page_config(page_title="Noise Monitoring System", layout="wide", page_icon="🔊")
    
    if not login_gate():
        st.title("🔊 Noise Monitoring System")
        st.caption("Real-time noise level monitoring across multiple locations in Singapore")
        st.info("👆 Please log in using the sidebar to continue.")
        st.stop()

    # Logout button
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.session_state["auth"] = False
        st.rerun()

    # Navigation
    st.sidebar.markdown("---")
    view_mode = st.sidebar.radio(
        "📊 View Mode",
        ["Dashboard", "Data Table", "Analytics"],
        help="Choose your preferred view"
    )

    # Info section
    with st.sidebar.expander("ℹ️ About", expanded=False):
        st.markdown(
            """
        **Noise Monitoring System**
        
        This dashboard displays noise level readings (in decibels) collected every minute from monitoring stations across Singapore.
        
        **View Modes:**
        - **Dashboard**: Real-time overview with latest readings
        - **Data Table**: Detailed tabular data with filtering
        - **Analytics**: Charts and statistical analysis
        
        **Noise Categories:**
        - 🟢 Quiet: < 50 dB
        - 🟡 Moderate: 50-70 dB
        - 🟠 Loud: 70-85 dB
        - 🔴 Very Loud: > 85 dB
        """
        )

    st.sidebar.header("🔍 Filters")
    st.sidebar.markdown("---")

    # Date range filter
    today = date.today()
    default_start = today - timedelta(days=7)

    date_selection = st.sidebar.date_input(
        "📅 Date Range",
        value=(default_start, today)
    )
    
    if isinstance(date_selection, (list, tuple)):
        if len(date_selection) == 2:
            start_date, end_date = date_selection
        elif len(date_selection) == 1:
            start_date = end_date = date_selection[0]
        else:
            start_date = end_date = None
    elif isinstance(date_selection, date):
        start_date = end_date = date_selection
    else:
        start_date = end_date = None

    st.sidebar.markdown("---")

    # Location filter
    all_ids = list(LOCATION_ID_TO_NAME.keys())
    selected_ids = st.sidebar.multiselect(
        "📍 Locations",
        options=all_ids,
        default=all_ids[:5] if view_mode != "Data Table" else all_ids,
        format_func=lambda x: LOCATION_ID_TO_NAME.get(x, x),
        help="Select one or more monitoring locations",
    )

    st.sidebar.markdown("---")

    # Value range filter
    st.sidebar.subheader("📊 Value Range (dB)")
    use_min = st.sidebar.checkbox("Filter by minimum value", value=False)
    vmin = None
    if use_min:
        vmin = st.sidebar.number_input(
            "Minimum Value (dB)",
            value=40.0,
            help="Filter readings above this value",
        )

    use_max = st.sidebar.checkbox("Filter by maximum value", value=False)
    vmax = None
    if use_max:
        vmax = st.sidebar.number_input(
            "Maximum Value (dB)",
            value=100.0,
            help="Filter readings below this value",
        )

    # Pagination (only for Data Table view)
    page = 0
    if view_mode == "Data Table":
        st.sidebar.markdown("---")
        st.sidebar.subheader("📄 Pagination")
        page = st.sidebar.number_input(
            "Page Number",
            min_value=0,
            value=0,
            step=1,
            help=f"Navigate through pages (each page shows {PAGE_SIZE} rows)",
        )

    if st.sidebar.button("🔄 Refresh Data", use_container_width=True):
        st.rerun()

    # Main content area
    st.title("🔊 Noise Monitoring System")
    st.caption("Real-time noise level monitoring across multiple locations in Singapore")

    try:
        with st.spinner("Loading data from database..."):
            df = fetch_page(page, PAGE_SIZE, start_date, end_date)
            filtered = filter_frame(df, start_date, end_date, selected_ids, vmin, vmax)

        if filtered.empty:
            st.warning("⚠️ No data found matching your filters.")
            st.info(
                """
            💡 Try adjusting:
            - **Date Range**: Select a wider date range
            - **Locations**: Select different or all locations
            - **Value Range**: Adjust or remove min/max value filters
            """
            )
            st.stop()

        # === DASHBOARD VIEW ===
        if view_mode == "Dashboard":
            # Latest readings cards
            st.markdown("### 🔴 Latest Readings")
            
            if not filtered.empty:
                latest_row = filtered.iloc[-1]
                
                # Create cards for each location
                cols = st.columns(4)
                col_idx = 0
                
                location_cols = [c for c in filtered.columns if c not in ("Date", "Time")]
                for loc in location_cols:
                    if loc in latest_row.index and not pd.isna(latest_row[loc]):
                        value = latest_row[loc]
                        color = get_noise_color(value)
                        category = get_noise_category(value)
                        
                        with cols[col_idx % 4]:
                            st.markdown(
                                f"""
                                <div style="padding: 1rem; border-radius: 0.5rem; 
                                     background-color: {color}20; border-left: 4px solid {color};">
                                    <div style="font-size: 0.9rem; color: #666;">{loc}</div>
                                    <div style="font-size: 2rem; font-weight: bold; color: {color};">
                                        {value:.1f} dB
                                    </div>
                                    <div style="font-size: 0.85rem; color: #888;">{category}</div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        col_idx += 1
            
            st.divider()
            
            # Summary statistics
            st.markdown("### 📊 Summary Statistics")
            col1, col2, col3, col4 = st.columns(4)

            numeric_cols = [c for c in filtered.columns if c not in ("Date", "Time")]
            if numeric_cols:
                all_values = []
                for col in numeric_cols:
                    all_values.extend(filtered[col].dropna().tolist())

                if all_values:
                    avg_val = sum(all_values) / len(all_values)
                    with col1:
                        st.metric("Total Records", len(filtered))
                    with col2:
                        st.metric("Average Reading", f"{avg_val:.2f} dB")
                    with col3:
                        st.metric("Min Reading", f"{min(all_values):.2f} dB")
                    with col4:
                        st.metric("Max Reading", f"{max(all_values):.2f} dB")
            
            st.divider()
            
            # Time series chart
            st.markdown("### 📈 Trends")
            location_names = [LOCATION_ID_TO_NAME.get(lid, lid) for lid in selected_ids]
            fig_ts = create_time_series_chart(filtered, location_names)
            if fig_ts:
                st.plotly_chart(fig_ts, use_container_width=True)

        # === DATA TABLE VIEW ===
        elif view_mode == "Data Table":
            # Summary statistics
            st.markdown("### 📊 Summary Statistics")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Records", len(filtered))

            numeric_cols = [c for c in filtered.columns if c not in ("Date", "Time")]
            if numeric_cols:
                all_values = []
                for col in numeric_cols:
                    all_values.extend(filtered[col].dropna().tolist())

                if all_values:
                    avg_val = sum(all_values) / len(all_values)
                    with col2:
                        st.metric("Average Reading", f"{avg_val:.2f} dB")
                    with col3:
                        st.metric("Min Reading", f"{min(all_values):.2f} dB")
                    with col4:
                        st.metric("Max Reading", f"{max(all_values):.2f} dB")

            st.divider()

            # Data table
            st.markdown("### 📋 Data Table")
            st.caption(
                f"Showing {len(filtered)} rows (page {page + 1}, page size {PAGE_SIZE}). "
                "Use filters in the sidebar to refine results."
            )

            display_df = filtered.copy()
            if "Date" in display_df.columns:
                display_df["Date"] = pd.to_datetime(display_df["Date"]).dt.strftime("%Y-%m-%d")
            if "Time" in display_df.columns:
                display_df["Time"] = display_df["Time"].astype(str)

            format_dict = {col: "{:.2f}" for col in numeric_cols if col in display_df.columns}
            if format_dict:
                styled_df = display_df.style.format(format_dict, na_rep="N/A")
                st.dataframe(styled_df, use_container_width=True, height=600, hide_index=True)
            else:
                st.dataframe(display_df, use_container_width=True, height=600, hide_index=True)

            # Download functionality
            st.divider()
            st.markdown("### 📥 Export Data")

            col_dl1, col_dl2 = st.columns(2)

            with col_dl1:
                csv = filtered.to_csv(index=False)
                timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
                filename = f"noise_readings_{timestamp}.csv"
                st.download_button(
                    label="📥 Download Current View (CSV)",
                    data=csv,
                    file_name=filename,
                    mime="text/csv",
                    use_container_width=True,
                    help="Download the currently filtered and displayed data",
                )

            with col_dl2:
                try:
                    excel_buffer = io.BytesIO()
                    filtered.to_excel(excel_buffer, index=False, engine="openpyxl")
                    excel_buffer.seek(0)
                    st.download_button(
                        label="📊 Download as Excel",
                        data=excel_buffer,
                        file_name=f"noise_readings_{timestamp}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                        help="Download data in Excel format (.xlsx)",
                    )
                except Exception:
                    st.info("💡 Excel export temporarily unavailable")

        # === ANALYTICS VIEW ===
        elif view_mode == "Analytics":
            location_names = [LOCATION_ID_TO_NAME.get(lid, lid) for lid in selected_ids]
            
            # Time series
            st.markdown("### 📈 Time Series Analysis")
            fig_ts = create_time_series_chart(filtered, location_names)
            if fig_ts:
                st.plotly_chart(fig_ts, use_container_width=True)
            
            # Two columns for additional charts
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 📊 Distribution Analysis")
                fig_dist = create_distribution_chart(filtered, location_names)
                if fig_dist:
                    st.plotly_chart(fig_dist, use_container_width=True)
            
            with col2:
                st.markdown("### ⏰ Hourly Patterns")
                fig_hourly = create_hourly_pattern(filtered, location_names)
                if fig_hourly:
                    st.plotly_chart(fig_hourly, use_container_width=True)
            
            # Heatmap
            st.markdown("### 🗺️ Noise Level Heatmap")
            fig_heatmap = create_heatmap(filtered, location_names)
            if fig_heatmap:
                st.plotly_chart(fig_heatmap, use_container_width=True)
            
            # Statistical summary table
            st.markdown("### 📋 Statistical Summary by Location")
            stats_data = []
            for loc in location_names:
                if loc in filtered.columns:
                    values = filtered[loc].dropna()
                    if not values.empty:
                        stats_data.append({
                            "Location": loc,
                            "Count": len(values),
                            "Mean": f"{values.mean():.2f}",
                            "Median": f"{values.median():.2f}",
                            "Std Dev": f"{values.std():.2f}",
                            "Min": f"{values.min():.2f}",
                            "Max": f"{values.max():.2f}",
                        })
            
            if stats_data:
                stats_df = pd.DataFrame(stats_data)
                st.dataframe(stats_df, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error("⚠️ Database Not Set Up or Error Connecting")
        st.info(
            f"""
        **The database tables might not be created yet, or Supabase credentials are missing.**

        To set up your database:

        1. Go to your Supabase SQL Editor
        2. Create the materialized view with the SQL from the setup documentation
        3. Set environment variable: `SUPABASE_WIDE_VIEW=wide_view_mv`
        4. Make sure `SUPABASE_URL` and `SUPABASE_ANON_KEY` are set

        Technical error: {str(e)}
        """
        )


if __name__ == "__main__":
    main()
