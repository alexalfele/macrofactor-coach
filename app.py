import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from google import genai

# --- Configuration & Setup ---
st.set_page_config(page_title="MacroCoach AI", page_icon="🥗", layout="wide")

# --- Helper Functions ---
def load_data(file):
    try:
        df = pd.read_csv(file)
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date')
        return df
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None

def analyze_adherence(df):
    """Calculates weekly adherence stats."""
    # Ensure we have data
    if df.empty: return None, None
    
    recent = df.tail(7) # Analyze last 7 days of data
    
    # Calculate stats with safety checks
    stats = {
        "avg_cals": recent['Calories (kcal)'].mean(),
        "target_cals": recent['Target Calories (kcal)'].mean(),
        "avg_protein": recent['Protein (g)'].mean(),
        "target_protein": recent['Target Protein (g)'].mean(),
        "current_weight": recent['Trend Weight (lbs)'].iloc[-1] if pd.notnull(recent['Trend Weight (lbs)'].iloc[-1]) else 0,
        "start_weight": recent['Trend Weight (lbs)'].iloc[0] if pd.notnull(recent['Trend Weight (lbs)'].iloc[0]) else 0,
        "low_protein_days": sum(recent['Protein (g)'] < (recent['Target Protein (g)'] - 10)),
        "high_cal_days": sum(recent['Calories (kcal)'] > (recent['Target Calories (kcal)'] + 100))
    }
    stats["weight_change"] = stats["current_weight"] - stats["start_weight"]
    return stats, recent

def get_ai_feedback(api_key, stats):
    """Sends summary data to Gemini AI using the new google-genai SDK."""
    try:
        # Initialize the new Client with the user's key
        client = genai.Client(api_key=api_key)
        
        prompt = f"""
        Act as an empathetic but evidence-based nutrition coach. 
        Analyze the following weekly data for a client:
        
        - Goal: Adherence and consistency.
        - Current Trend Weight: {stats['current_weight']:.1f} lbs
        - Weight Change (7 days): {stats['weight_change']:+.2f} lbs
        - Average Calories: {stats['avg_cals']:.0f} (Target: {stats['target_cals']:.0f})
        - High Calorie Days (>100kcal over): {stats['high_cal_days']}
        - Average Protein: {stats['avg_protein']:.0f}g (Target: {stats['target_protein']:.0f}g)
        - Low Protein Days (>10g under): {stats['low_protein_days']}
        
        Provide a specific, actionable coaching assessment in markdown.
        1. Start with a "Wins" section.
        2. Identify one major area for improvement.
        3. Give a practical tip to fix that improvement area.
        4. Keep the tone encouraging but direct.
        """
        
        # New API Call Structure
        response = client.models.generate_content(
            model="gemini-2.0-flash", 
            contents=prompt
        )
        return response.text
        
    except Exception as e:
        return f"Error contacting AI: {e}"

# --- Main App Layout ---
st.title("🥗 MacroCoach AI")
st.markdown("### Your Personal, Private Nutritionist")

# Sidebar
st.sidebar.header("1. Settings")
api_key = st.sidebar.text_input("Enter Google Gemini API Key", type="password", help="Get one at aistudio.google.com")

st.sidebar.header("2. Data")
uploaded_file = st.sidebar.file_uploader("Upload 'Quick Export' CSV", type=['csv'])

# Main Logic
if uploaded_file is not None:
    df = load_data(uploaded_file)
    if df is not None:
        stats, recent_df = analyze_adherence(df)
        
        if stats:
            # Dashboard Row
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Weight Trend", f"{stats['current_weight']:.1f} lbs", f"{stats['weight_change']:+.1f} lbs")
            col2.metric("Avg Calories", f"{stats['avg_cals']:.0f}", f"{stats['avg_cals'] - stats['target_cals']:.0f} vs Target")
            col3.metric("Avg Protein", f"{stats['avg_protein']:.0f}g", f"{stats['avg_protein'] - stats['target_protein']:.0f} vs Target")
            col4.metric("Adherence Score", f"{100 - (stats['high_cal_days']*10)}%", help="Rough score based on hit days")

            # Visuals Row
            st.subheader("Weekly Trends")
            chart_col1, chart_col2 = st.columns(2)
            
            with chart_col1:
                # Calorie Chart
                fig, ax = plt.subplots(figsize=(5, 3))
                # Dynamic colors: Green if within 100kcal of target, else Orange
                colors = ['green' if abs(x - t) < 100 else 'orange' for x, t in zip(recent_df['Calories (kcal)'], recent_df['Target Calories (kcal)'])]
                ax.bar(recent_df['Date'], recent_df['Calories (kcal)'], color=colors, alpha=0.7)
                ax.plot(recent_df['Date'], recent_df['Target Calories (kcal)'], color='black', linestyle='--')
                ax.set_title("Calories vs Target")
                ax.tick_params(axis='x', rotation=45)
                st.pyplot(fig)
                
            with chart_col2:
                 # Weight Chart
                st.line_chart(recent_df.set_index('Date')[['Trend Weight (lbs)', 'Weight (lbs)']])

            # AI Section
            st.divider()
            st.subheader("🤖 AI Coaching Report")
            
            if api_key:
                if st.button("Generate Coach Analysis"):
                    with st.spinner("Analyzing your week..."):
                        feedback = get_ai_feedback(api_key, stats)
                        st.markdown(feedback)
            else:
                st.warning("👈 Enter your AI API Key in the sidebar to unlock personal coaching.")
        else:
            st.error("Could not calculate statistics. Please check your data.")

else:
    st.info("👋 Welcome! Please upload your MacroFactor 'Quick Export' CSV to get started.")
