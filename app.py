import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('encoder.pkl', 'rb') as f:
    le = pickle.load(f)

st.set_page_config(page_title="Business Optimizer", page_icon="📊", layout="wide")
st.title("Business Optimization with Technology")
st.markdown("**Enter your real business data and get instant AI-powered optimization report**")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["Enter Business Data", "View Results and Report", "ROI Calculator"])

with tab1:
    st.subheader("Enter Your Business Department Details")
    st.info("Fill all fields below and click Analyze.")

    col1, col2 = st.columns(2)

    with col1:
        company_name = st.text_input("Company Name", placeholder="e.g. ABC Pvt Ltd")
        manager_name = st.text_input("Manager Name", placeholder="e.g. Ravi Kumar")
        department = st.selectbox("Department", ['Sales', 'HR', 'Operations', 'IT', 'Finance'])
        employees = st.number_input("Number of Employees", min_value=1, max_value=10000, value=20)
        monthly_revenue = st.number_input("Monthly Revenue (Rs)", min_value=0, max_value=100000000, value=500000, step=10000)

    with col2:
        monthly_expenses = st.number_input("Monthly Expenses (Rs)", min_value=0, max_value=100000000, value=300000, step=10000)
        overtime_hours = st.number_input("Overtime Hours This Month", min_value=0, max_value=1000, value=40)
        process_errors = st.number_input("Number of Process Errors", min_value=0, max_value=500, value=5)
        customer_complaints = st.number_input("Customer Complaints", min_value=0, max_value=500, value=3)
        tech_tools_used = st.number_input("Number of Tech Tools Used", min_value=0, max_value=50, value=4)

    st.markdown("---")
    analyze = st.button("Analyze My Business Now")

    if analyze:
        if company_name == "" or manager_name == "":
            st.warning("Please enter Company Name and Manager Name.")
        else:
            st.session_state['analyzed'] = True
            st.session_state['data'] = {
                'company_name': company_name,
                'manager_name': manager_name,
                'department': department,
                'employees': employees,
                'monthly_revenue': monthly_revenue,
                'monthly_expenses': monthly_expenses,
                'overtime_hours': overtime_hours,
                'process_errors': process_errors,
                'customer_complaints': customer_complaints,
                'tech_tools_used': tech_tools_used,
            }
            st.success("Analysis complete! Go to View Results and Report tab.")

with tab2:
    if 'analyzed' not in st.session_state:
        st.warning("Please fill the form in Enter Business Data tab first.")
    else:
        d = st.session_state['data']

        profit_margin = (
            (d['monthly_revenue'] - d['monthly_expenses']) / d['monthly_revenue'] * 100
            if d['monthly_revenue'] > 0 else 0
        )

        dept_enc = le.transform([d['department']])[0]

        input_df = pd.DataFrame([{
            'department_enc': dept_enc,
            'employees': d['employees'],
            'monthly_revenue': d['monthly_revenue'],
            'monthly_expenses': d['monthly_expenses'],
            'overtime_hours': d['overtime_hours'],
            'process_errors': d['process_errors'],
            'customer_complaints': d['customer_complaints'],
            'tech_tools_used': d['tech_tools_used'],
            'profit_margin': profit_margin
        }])

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        monthly_loss = int(probability * d['monthly_expenses'] * 0.2)

        st.subheader("Business Optimization Report")
        st.markdown(
            f"**Company:** {d['company_name']} | "
            f"**Manager:** {d['manager_name']} | "
            f"**Department:** {d['department']} | "
            f"**Date:** {datetime.today().strftime('%d %B %Y')}"
        )
        st.markdown("---")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Employees", d['employees'])
        k2.metric("Monthly Revenue", f"Rs {d['monthly_revenue']:,}")
        k3.metric("Monthly Expenses", f"Rs {d['monthly_expenses']:,}")
        k4.metric("Profit Margin", f"{profit_margin:.1f}%")
        k5.metric("Inefficiency Risk", f"{probability*100:.1f}%")

        st.markdown("---")

        if prediction == 1:
            st.error(f"WARNING: {d['department']} department is INEFFICIENT - Risk Level: {probability*100:.1f}%")
        else:
            st.success(f"GOOD: {d['department']} department is EFFICIENT - Risk Level: {probability*100:.1f}%")

        st.markdown("---")
        st.subheader("Problem Analysis")

        problems = []
        solutions = []

        if d['overtime_hours'] > 80:
            problems.append(f"Overtime hours too high: {d['overtime_hours']} hrs")
            solutions.append("Automate repetitive tasks using RPA tools")

        if d['process_errors'] > 15:
            problems.append(f"Process errors too high: {d['process_errors']} errors")
            solutions.append("Implement quality control checklist system")

        if d['customer_complaints'] > 10:
            problems.append(f"Customer complaints high: {d['customer_complaints']} complaints")
            solutions.append("Deploy AI chatbot for faster customer response")

        if d['tech_tools_used'] < 3:
            problems.append(f"Low tech adoption: only {d['tech_tools_used']} tools used")
            solutions.append("Introduce project management and automation tools")

        if profit_margin < 20:
            problems.append(f"Low profit margin: {profit_margin:.1f}%")
            solutions.append("Review and cut unnecessary expense categories")

        if d['monthly_expenses'] > d['monthly_revenue']:
            problems.append("Expenses exceed revenue - running at a loss")
            solutions.append("Immediately audit and reduce operational costs")

        if problems:
            col_p, col_s = st.columns(2)
            with col_p:
                st.markdown("**Problems Found:**")
                for p in problems:
                    st.error(f"X  {p}")
            with col_s:
                st.markdown("**Recommended Solutions:**")
                for s in solutions:
                    st.success(f"OK  {s}")
        else:
            st.success("No major problems found. Department is well optimized.")

        st.markdown("---")
        st.subheader("Financial Summary")

        f1, f2, f3, f4 = st.columns(4)
        f1.metric(
            "Monthly Profit/Loss",
            f"Rs {d['monthly_revenue'] - d['monthly_expenses']:,}",
            delta="Profit" if d['monthly_revenue'] > d['monthly_expenses'] else "Loss"
        )
        f2.metric("Annual Revenue", f"Rs {d['monthly_revenue']*12:,}")
        f3.metric("Annual Expenses", f"Rs {d['monthly_expenses']*12:,}")
        f4.metric("Monthly Loss due to Inefficiency", f"Rs {monthly_loss:,}")

        st.markdown("---")
        st.subheader("Visual Analysis")

        c1, c2 = st.columns(2)

        with c1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=probability * 100,
                title={'text': "Inefficiency Risk %"},
                delta={'reference': 50},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkred" if probability > 0.5 else "green"},
                    'steps': [
                        {'range': [0, 40], 'color': "#d4edda"},
                        {'range': [40, 70], 'color': "#fff3cd"},
                        {'range': [70, 100], 'color': "#f8d7da"},
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            st.plotly_chart(fig_gauge)

        with c2:
            factors = {
                'Employees': d['employees'],
                'Overtime': d['overtime_hours'],
                'Errors': d['process_errors'],
                'Complaints': d['customer_complaints'],
                'Tech Tools': d['tech_tools_used'],
            }
            fig_bar = px.bar(
                x=list(factors.keys()),
                y=list(factors.values()),
                color=list(factors.values()),
                color_continuous_scale='RdYlGn_r',
                title='Your Department Input Factors',
                labels={'x': 'Factor', 'y': 'Value'}
            )
            st.plotly_chart(fig_bar)

        fig_rev = px.bar(
            x=['Monthly Revenue', 'Monthly Expenses'],
            y=[d['monthly_revenue'], d['monthly_expenses']],
            color=['Monthly Revenue', 'Monthly Expenses'],
            color_discrete_map={
                'Monthly Revenue': '#1D9E75',
                'Monthly Expenses': '#E24B4A'
            },
            title='Revenue vs Expenses'
        )
        st.plotly_chart(fig_rev)

        features = [
            'Department', 'Employees', 'Revenue', 'Expenses',
            'Overtime', 'Errors', 'Complaints', 'Tech Tools', 'Profit Margin'
        ]
        importance_df = pd.DataFrame({
            'Factor': features,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=True)

        fig_imp = px.bar(
            importance_df,
            x='Importance',
            y='Factor',
            orientation='h',
            color='Importance',
            color_continuous_scale='Teal',
            title='AI - What Factors Drive Inefficiency Most'
        )
        st.plotly_chart(fig_imp)

        st.markdown("---")
        st.subheader("Final Verdict")

        if prediction == 1:
            st.error(
                f"{d['company_name']} - {d['department']} Department needs immediate optimization. "
                f"Estimated monthly loss: Rs {monthly_loss:,}. Annual loss: Rs {monthly_loss*12:,}."
            )
        else:
            st.success(
                f"{d['company_name']} - {d['department']} Department is performing well "
                f"with {profit_margin:.1f}% profit margin. Continue current practices."
            )

with tab3:
    st.subheader("ROI Calculator - How Much Will Optimization Save?")
    st.info("Enter your numbers to calculate exact savings.")

    r1, r2 = st.columns(2)

    with r1:
        num_dept = st.number_input("Number of Departments", 1, 50, 5)
        avg_expense = st.number_input("Average Monthly Expense (Rs)", 10000, 10000000, 200000, step=10000)
        opt_pct = st.slider("Expected Optimization Percentage", 5, 40, 20)
        tool_cost = st.number_input("One-time Tool Implementation Cost (Rs)", 0, 1000000, 50000, step=5000)

    monthly_saving = num_dept * avg_expense * (opt_pct / 100)
    annual_saving = monthly_saving * 12
    payback_months = tool_cost / monthly_saving if monthly_saving > 0 else 0
    three_year_roi = (annual_saving * 3) - tool_cost

    with r2:
        st.markdown("### Results")
        st.metric("Monthly Savings", f"Rs {monthly_saving:,.0f}")
        st.metric("Annual Savings", f"Rs {annual_saving:,.0f}")
        st.metric("Payback Period", f"{payback_months:.1f} months")
        st.metric("3-Year Net ROI", f"Rs {three_year_roi:,.0f}")

    st.markdown("---")

    months = list(range(1, 37))
    cumulative = [monthly_saving * m - tool_cost for m in months]

    fig_roi = px.line(
        x=months,
        y=cumulative,
        markers=True,
        title='3-Year Cumulative Savings Projection',
        labels={'x': 'Month', 'y': 'Net Savings (Rs)'}
    )
    fig_roi.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="Break Even")
    fig_roi.update_traces(line_color='#1D9E75', line_width=3)
    st.plotly_chart(fig_roi)

    st.markdown("---")
    st.subheader("Technology Stack")

    t1, t2, t3, t4 = st.columns(4)
    t1.info("ML Model\nGradient Boosting\n93% Accuracy")
    t2.info("Frontend\nStreamlit\nLive Dashboard")
    t3.info("Charts\nPlotly\nInteractive")
    t4.info("Data\nPandas + NumPy\nReal-time Pipeline")
