"""
Streamlit Demo for MarketingAgent

Interactive web interface for demonstrating autonomous marketing capabilities.

Usage:
    streamlit run demo_streamlit.py
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path
import json
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from agent import MarketingAgent
from data import DataLoader
from tools import ChurnPredictionTool, RFMSegmentationTool


# Page config
st.set_page_config(
    page_title="MarketingAgent Demo",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_data():
    """Load and cache datasets"""
    loader = DataLoader()
    try:
        telco_df = loader.load_telco_churn()
        retail_df = loader.load_uci_retail()
        loader.load_to_database(retail_df, telco_df)
        return telco_df, retail_df, True
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, False


@st.cache_resource
def get_agent():
    """Initialize and cache the agent"""
    return MarketingAgent(verbose=False)


@st.cache_resource
def train_churn_model(_telco_df):
    """Train and cache churn model"""
    churn_tool = ChurnPredictionTool()
    train_metrics = churn_tool.train(_telco_df)
    return churn_tool, train_metrics


def main():
    # Header
    st.title("🎯 MarketingAgent")
    st.caption("Autonomous Marketing Campaign Execution using ReAct Framework")

    # Sidebar navigation
    with st.sidebar:
        st.markdown("### Navigation")

        page = st.radio(
            "Select Page",
            ["Home", "Agent Demo", "Customer Analytics", "Churn Analysis", "Campaign Generator"],
            label_visibility="collapsed",
            format_func=lambda x: {
                "Home": "🏠 Home",
                "Agent Demo": "🤖 Agent Demo",
                "Customer Analytics": "📊 Customer Analytics",
                "Churn Analysis": "⚠️ Churn Analysis",
                "Campaign Generator": "📧 Campaign Generator"
            }[x]
        )

        st.divider()
        st.markdown("### Status")

        # API Key status
        if config.OPENAI_API_KEY:
            st.success("✅ API Key Configured")
        else:
            st.error("❌ API Key Missing")

        # Data status
        telco_df, retail_df, data_loaded = load_data()
        if data_loaded:
            st.success("✅ Data Loaded")
        else:
            st.warning("⚠️ Data Not Loaded")

        st.divider()
        st.caption("MarketingAgent v1.0 | Built with Streamlit")

    # Route to pages
    if page == "Home":
        show_home_page()
    elif page == "Agent Demo":
        show_agent_demo(telco_df, retail_df)
    elif page == "Customer Analytics":
        show_customer_analytics(retail_df)
    elif page == "Churn Analysis":
        show_churn_analysis(telco_df)
    elif page == "Campaign Generator":
        show_campaign_generator()


def show_home_page():
    """Display home page with overview"""

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("""
        ## Welcome to MarketingAgent

        An open-source proof-of-concept demonstrating **autonomous marketing campaign execution**
        using the **ReAct (Reason + Act)** framework powered by Large Language Models.

        ### What can MarketingAgent do?

        - 🧠 **Autonomous Decision Making** - Reason through complex marketing objectives step-by-step
        - 📊 **Customer Intelligence** - Segment customers using RFM analysis
        - ⚠️ **Churn Prevention** - Identify at-risk customers with ML models
        - 📧 **Campaign Generation** - Create targeted campaigns and email content
        - 💰 **Budget Optimization** - Allocate resources across segments intelligently
        """)

    with col2:
        st.markdown("### Key Results")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Task Completion", "87%", "13/15 tasks")
            st.metric("RFM Agreement", "92%")
        with col_b:
            st.metric("Churn AUC", "0.84")
            st.metric("Avg Steps", "4.2", "per task")

    st.divider()

    # Architecture section
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### Architecture")
        st.code("""
┌─────────────────────────────────────────┐
│         🧠 Reasoning Layer              │
│       (ReAct Agent + LLM)               │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│            🔧 Tool Layer                │
│  SQL │ RFM │ Churn │ Campaign │ Email   │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│            💾 Data Layer                │
│        (SQLite Database)                │
└─────────────────────────────────────────┘
        """, language=None)

    with col2:
        st.markdown("### Available Tools")

        tools_data = {
            "Tool": ["sql_query", "rfm_segment", "predict_churn", "generate_campaign", "generate_email", "allocate_budget"],
            "Description": [
                "Natural language to SQL translation",
                "RFM customer segmentation",
                "ML-based churn scoring",
                "Campaign strategy creation",
                "Email content generation",
                "Budget optimization"
            ]
        }
        st.dataframe(pd.DataFrame(tools_data), hide_index=True, use_container_width=True)

    st.divider()

    # Getting started
    st.markdown("### 🚀 Getting Started")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("**1. Configure API Key**\n\nSet your `OPENAI_API_KEY` in the environment or .env file.")

    with col2:
        st.info("**2. Load Data**\n\nData loads automatically from UCI Retail and IBM Telco datasets.")

    with col3:
        st.info("**3. Run Agent**\n\nNavigate to Agent Demo and enter a marketing objective!")


def show_agent_demo(telco_df, retail_df):
    """Interactive agent demo page"""

    st.header("🤖 Agent Demo")
    st.markdown("Enter a marketing objective and watch the AI agent reason through it step-by-step.")

    # Check API key
    if not config.OPENAI_API_KEY:
        st.warning("⚠️ **API Key Required** - Please set your OPENAI_API_KEY in the environment to use the agent.")
        return

    # Train churn model in background
    if telco_df is not None:
        with st.spinner("Preparing models..."):
            churn_tool, _ = train_churn_model(telco_df)

    st.divider()

    # Input section
    col1, col2 = st.columns([3, 1])

    with col1:
        # Preset objectives
        presets = {
            "Select a preset objective...": "",
            "🎯 Identify High-Risk Churners": "Identify customers at high risk of churning and recommend a retention strategy for the top 5 at-risk customers.",
            "📊 Customer Segmentation": "Segment customers using RFM analysis and describe each segment's characteristics and recommended actions.",
            "📧 Re-engagement Campaign": "Design a re-engagement email campaign for customers who haven't purchased in 90 days.",
            "💰 Budget Optimization": "Allocate a $10,000 marketing budget across customer segments to maximize ROI."
        }

        preset = st.selectbox("**Quick Presets**", list(presets.keys()))

        objective = st.text_area(
            "**Marketing Objective**",
            value=presets[preset],
            height=120,
            placeholder="Describe what you want the agent to accomplish..."
        )

    with col2:
        st.markdown("**Settings**")
        max_steps = st.slider("Max Steps", 3, 15, 10, help="Maximum reasoning steps before stopping")

        st.markdown("")
        run_button = st.button("🚀 **Run Agent**", type="primary", use_container_width=True)

    st.divider()

    # Run agent
    if run_button and objective:
        agent = get_agent()
        agent.max_iterations = max_steps

        # Use st.status for live progress updates
        with st.status("🤔 **Agent is reasoning...**", expanded=True) as status:
            steps_log = []

            # Create a callback to update UI during agent execution
            def step_callback(step_num, thought, action, action_params, observation):
                steps_log.append({
                    'step': step_num,
                    'thought': thought,
                    'action': action,
                    'params': action_params,
                    'observation': observation
                })
                # Update status with current step
                status.update(label=f"🤔 **Step {step_num}:** {action or 'Thinking'}...")
                st.write(f"**Step {step_num}** - {action or 'Finalizing'}")
                if thought:
                    st.caption(f"💭 {thought[:200]}..." if len(thought) > 200 else f"💭 {thought}")
                if action:
                    st.code(f"{action}({json.dumps(action_params) if action_params else ''})")

            # Run agent with streaming output
            start_time = time.time()
            result = agent.run(objective, step_callback=step_callback)
            elapsed_time = time.time() - start_time

            if result['success']:
                status.update(label="✅ **Agent completed successfully!**", state="complete", expanded=False)
            else:
                status.update(label="⚠️ **Agent reached max steps**", state="error", expanded=False)

        # Results section
        st.markdown("### Results")

        # Status banner
        if result['success']:
            st.success("✅ **Objective Completed Successfully**")
        else:
            st.warning("⚠️ **Agent did not complete the objective within max steps**")

        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Steps Taken", result['steps'])
        with col2:
            tools_used = len(set(s.get('action') for s in result['trace'] if s.get('action')))
            st.metric("Tools Used", tools_used)
        with col3:
            st.metric("Time", f"{elapsed_time:.1f}s")
        with col4:
            st.metric("Status", "Success" if result['success'] else "Incomplete")

        st.divider()

        # Final Answer
        st.markdown("### 📝 Final Answer")
        st.markdown(result['answer'])

        st.divider()

        # Reasoning Trace
        st.markdown("### 🔍 Reasoning Trace")
        st.caption("Expand each step to see the agent's thought process")

        for step in result['trace']:
            step_num = step['step']
            action_name = step.get('action', 'Thinking')

            with st.expander(f"**Step {step_num}** - {action_name}", expanded=(step_num == 1)):
                # Thought
                if step.get('thought'):
                    st.markdown("**💭 Thought**")
                    st.markdown(step['thought'])

                # Action
                if step.get('action'):
                    st.markdown(f"**🔧 Action:** `{step['action']}`")
                    if step.get('action_params'):
                        st.json(step['action_params'])

                # Observation
                if step.get('observation'):
                    st.markdown("**👁️ Observation**")
                    obs = step['observation']
                    if len(obs) > 1500:
                        obs = obs[:1500] + "\n... [truncated]"
                    st.text(obs)


def show_customer_analytics(retail_df):
    """Customer analytics page with RFM segmentation"""

    st.header("📊 Customer Analytics")
    st.markdown("Analyze customer behavior and segment your audience using RFM analysis.")

    if retail_df is None:
        st.error("❌ Retail data not loaded. Please check data preparation.")
        return

    st.divider()

    # Summary stats
    st.markdown("### Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Transactions", f"{len(retail_df):,}")
    with col2:
        st.metric("Customers", f"{retail_df['CustomerID'].nunique():,}")
    with col3:
        st.metric("Total Revenue", f"${retail_df['TotalAmount'].sum():,.0f}")
    with col4:
        st.metric("Avg Order", f"${retail_df['TotalAmount'].mean():.2f}")

    st.divider()

    # RFM Analysis
    st.markdown("### RFM Segmentation")
    st.markdown("""
    RFM analysis segments customers based on:
    - **Recency**: How recently they purchased
    - **Frequency**: How often they purchase
    - **Monetary**: How much they spend
    """)

    if st.button("🔄 **Run RFM Analysis**", type="primary"):
        with st.spinner("Analyzing customer segments..."):
            rfm_tool = RFMSegmentationTool()
            result = rfm_tool.execute(
                data=retail_df[['CustomerID', 'InvoiceDate', 'TotalAmount']],
                customer_id_col='CustomerID',
                date_col='InvoiceDate',
                amount_col='TotalAmount'
            )

            if result.success:
                rfm_detail = result.data['rfm_detail']
                segment_summary = result.data['segment_summary']

                st.success(f"✅ Segmented {len(rfm_detail):,} customers into {len(segment_summary)} segments")

                # Charts row
                col1, col2 = st.columns(2)

                with col1:
                    fig = px.pie(
                        segment_summary,
                        values='Customer_Count',
                        names='Segment',
                        title='Customer Segment Distribution'
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    fig = px.bar(
                        segment_summary.sort_values('Avg_Revenue', ascending=True),
                        x='Avg_Revenue',
                        y='Segment',
                        orientation='h',
                        title='Average Revenue by Segment'
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # Second row of charts
                col1, col2 = st.columns(2)

                with col1:
                    fig = px.histogram(
                        rfm_detail,
                        x='RFM_Avg',
                        nbins=25,
                        title='RFM Score Distribution'
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    fig = px.scatter(
                        rfm_detail.sample(min(1000, len(rfm_detail))),
                        x='Recency',
                        y='Monetary',
                        color='Segment',
                        title='Recency vs Monetary by Segment',
                        opacity=0.6
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # Segment summary table
                st.markdown("### Segment Summary")
                st.dataframe(segment_summary, use_container_width=True)
            else:
                st.error(f"❌ RFM analysis failed: {result.message}")


def show_churn_analysis(telco_df):
    """Churn analysis page"""

    st.header("⚠️ Churn Analysis")
    st.markdown("Predict which customers are at risk of churning using machine learning.")

    if telco_df is None:
        st.error("❌ Telco data not loaded. Please check data preparation.")
        return

    st.divider()

    # Dataset overview
    churn_rate = (telco_df['Churn'] == 'Yes').mean()
    churned_count = (telco_df['Churn'] == 'Yes').sum()

    st.markdown("### Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Customers", f"{len(telco_df):,}")
    with col2:
        st.metric("Churned", f"{churned_count:,}")
    with col3:
        st.metric("Churn Rate", f"{churn_rate:.1%}")
    with col4:
        st.metric("Avg Tenure", f"{telco_df['tenure'].mean():.0f} months")

    st.divider()

    # Churn prediction
    st.markdown("### Churn Risk Scoring")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        The churn prediction model uses **XGBoost** to score customers on their likelihood of churning.
        Adjust the risk threshold to see how many customers fall into the high-risk category.
        """)

    with col2:
        threshold = st.slider("**Risk Threshold**", 0.3, 0.9, 0.7, 0.05,
                            help="Customers with churn probability above this threshold are considered high-risk")

    if st.button("🔄 **Run Churn Prediction**", type="primary"):
        with st.spinner("Training model and scoring customers..."):
            churn_tool, train_metrics = train_churn_model(telco_df)

            st.success(f"✅ Model trained with AUC: **{train_metrics['auc']:.3f}**")

            # Score customers
            result = churn_tool.execute(
                data=telco_df,
                threshold=threshold,
                return_all=True
            )

            if result.success:
                predictions = result.data
                high_risk = predictions[predictions['churn_probability'] >= threshold]

                # Model performance metrics
                st.markdown("### Model Performance")

                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.metric("AUC", f"{train_metrics['auc']:.3f}")
                with col2:
                    st.metric("Accuracy", f"{train_metrics['accuracy']:.3f}")
                with col3:
                    st.metric("Precision", f"{train_metrics['precision']:.3f}")
                with col4:
                    st.metric("Recall", f"{train_metrics['recall']:.3f}")
                with col5:
                    st.metric("F1 Score", f"{train_metrics['f1']:.3f}")

                st.divider()

                # Risk distribution charts
                st.markdown("### Risk Distribution")

                col1, col2 = st.columns(2)

                with col1:
                    risk_counts = predictions['risk_level'].value_counts()
                    fig = px.bar(
                        x=risk_counts.index,
                        y=risk_counts.values,
                        title='Risk Level Distribution',
                        labels={'x': 'Risk Level', 'y': 'Count'},
                        color=risk_counts.index,
                        color_discrete_map={'Low': '#22c55e', 'Medium': '#eab308', 'High': '#f97316', 'Critical': '#ef4444'}
                    )
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    fig = px.histogram(
                        predictions,
                        x='churn_probability',
                        nbins=30,
                        title='Churn Probability Distribution'
                    )
                    fig.add_vline(x=threshold, line_dash="dash", line_color="red",
                                annotation_text=f"Threshold: {threshold}")
                    st.plotly_chart(fig, use_container_width=True)

                # High risk customers table
                st.markdown(f"### 🚨 High Risk Customers ({len(high_risk):,} total)")
                st.caption(f"Showing top 20 customers with churn probability >= {threshold}")

                display_df = high_risk.head(20).copy()
                display_df['churn_probability'] = display_df['churn_probability'].apply(lambda x: f"{x:.1%}")

                st.dataframe(display_df, use_container_width=True)
            else:
                st.error(f"❌ Churn prediction failed: {result.message}")


def show_campaign_generator():
    """Campaign generation page"""

    st.header("📧 Campaign Generator")
    st.markdown("Create targeted marketing campaigns and email content using AI.")

    if not config.OPENAI_API_KEY:
        st.warning("⚠️ **API Key Required** - Please set your OPENAI_API_KEY to generate campaigns.")
        return

    st.divider()

    # Campaign configuration
    st.markdown("### Campaign Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        segment = st.selectbox(
            "**Target Segment**",
            ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Hibernating", "Lost", "New Customers"],
            help="Customer segment to target with this campaign"
        )

        objective = st.selectbox(
            "**Campaign Objective**",
            ["retention", "reactivation", "upsell", "cross-sell", "acquisition"],
            help="Primary goal of the campaign"
        )

    with col2:
        channel = st.selectbox(
            "**Primary Channel**",
            ["email", "sms", "push", "social", "display"],
            help="Main channel for campaign delivery"
        )

        budget = st.number_input(
            "**Budget ($)**",
            min_value=0,
            max_value=100000,
            value=5000,
            step=500,
            help="Campaign budget in USD"
        )

    with col3:
        duration = st.slider(
            "**Duration (days)**",
            7, 90, 30,
            help="Campaign duration in days"
        )

        brand_tone = st.text_input(
            "**Brand Tone**",
            "professional yet friendly, helpful, trustworthy",
            help="Describe your brand's voice and tone"
        )

    st.divider()

    # Generate button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        generate_button = st.button("🎨 **Generate Campaign**", type="primary", use_container_width=True)

    if generate_button:
        from tools import CampaignGenerationTool, EmailGenerationTool

        with st.spinner("Generating campaign strategy..."):
            campaign_tool = CampaignGenerationTool()
            result = campaign_tool.execute(
                segment=segment,
                objective=objective,
                channel=channel,
                budget=float(budget),
                duration_days=duration,
                brand_guidelines=brand_tone
            )

            if result.success:
                st.success("✅ Campaign generated successfully!")

                st.divider()

                # Campaign overview
                st.markdown("### 📋 Campaign Strategy")
                st.markdown(result.data['campaign_document'])

                # Generate email if email channel
                if channel == "email":
                    st.divider()
                    st.markdown("### ✉️ Email Content")

                    with st.spinner("Generating email content..."):
                        email_tool = EmailGenerationTool()
                        email_result = email_tool.execute(
                            purpose=objective,
                            segment=segment,
                            offer=result.data['sections'].get('offer', ''),
                            brand_tone=brand_tone
                        )

                        if email_result.success:
                            email = email_result.data['email']

                            col1, col2 = st.columns([2, 1])

                            with col1:
                                st.markdown(f"**Subject Line:** {email['subject_line']}")
                                st.markdown(f"**Preview Text:** _{email['preview_text']}_")
                                st.divider()
                                st.markdown(f"## {email['headline']}")
                                st.markdown(email['body'])
                                st.markdown(f"\n**[{email['cta']}]**")

                            with col2:
                                st.markdown("**Email Stats**")
                                st.metric("Subject Length", f"{len(email['subject_line'])} chars")
                                st.metric("Body Length", f"{len(email['body'])} chars")
                                st.metric("Target Segment", segment)
                                st.metric("Objective", objective.title())

                            # HTML Preview
                            with st.expander("📄 View HTML Preview"):
                                st.components.v1.html(
                                    email_result.data['html_preview'],
                                    height=500,
                                    scrolling=True
                                )
                        else:
                            st.warning(f"Email generation failed: {email_result.message}")
            else:
                st.error(f"❌ Campaign generation failed: {result.message}")


if __name__ == "__main__":
    main()
