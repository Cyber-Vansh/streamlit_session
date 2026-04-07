import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

st.set_page_config(page_title="Linear Regression Lab", layout="wide")

# --- DATA PERSISTENCE ---
if 'x_data' not in st.session_state:
    st.session_state.x_data = np.linspace(0, 10, 20)
    st.session_state.y_data = 2 * st.session_state.x_data + 5 + np.random.normal(0, 1, 20)

# --- SIDEBAR: DATA FACTORY ---
with st.sidebar:
    st.header("🛠️ Data Factory")
    if st.button("🔄 Generate New Random Dataset"):
        st.session_state.x_data = np.linspace(0, 10, 20)
        st.session_state.y_data = 2 * st.session_state.x_data + 5 + np.random.normal(0, 1, 20)
    
    st.subheader("Inject Point (Outliers)")
    new_x = st.number_input("X Value", 0.0, 10.0, 5.0)
    new_y = st.number_input("Y Value", 0.0, 50.0, 25.0)
    if st.button("➕ Add Point"):
        st.session_state.x_data = np.append(st.session_state.x_data, new_x)
        st.session_state.y_data = np.append(st.session_state.y_data, new_y)

    st.divider()
    mode = st.radio("Model Control", ["Manual Tuning", "Auto-Gradient Descent"])

# --- CORE LOGIC ---
X, Y = st.session_state.x_data, st.session_state.y_data

if mode == "Manual Tuning":
    m = st.slider("Slope (m)", -5.0, 5.0, 1.0, 0.1)
    b = st.slider("Intercept (b)", -10.0, 10.0, 5.0, 0.5)
else:
    lr = st.select_slider("Learning Rate (α)", [0.001, 0.01, 0.05, 0.1], value=0.01)
    steps = st.slider("Training Iterations", 1, 200, 50)
    m, b = 0.0, 0.0
    for _ in range(steps):
        y_pred = m * X + b
        m -= lr * (-2/len(X)) * sum(X * (Y - y_pred))
        b -= lr * (-2/len(X)) * sum(Y - y_pred)
    st.success(f"Optimized: y = {m:.2f}x + {b:.2f}")

# --- DASHBOARD ---
y_final = m * X + b
mse = np.mean((Y - y_final)**2)

col1, col2 = st.columns([2, 1])

with col1:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X, Y, color="#2c3e50", alpha=0.7, label="Actual Data")
    ax.plot(X, y_final, color="#e74c3c", linewidth=3, label="Model Prediction")
    for i in range(len(X)):
        ax.vlines(X[i], Y[i], y_final[i], colors="gray", alpha=0.3, linestyles="--")
    ax.set_title("Data Distribution & Residuals")
    ax.legend()
    st.pyplot(fig)

with col2:
    st.metric("Loss (MSE)", f"{mse:.4f}")
    
    # 3D Loss Landscape
    m_range = np.linspace(m-3, m+3, 20)
    b_range = np.linspace(b-3, b+3, 20)
    M, B = np.meshgrid(m_range, b_range)
    Z = np.array([np.mean((Y - (mi*X + bi))**2) for mi, bi in zip(np.ravel(M), np.ravel(B))]).reshape(M.shape)
    
    fig3d = go.Figure(data=[go.Surface(z=Z, x=m_range, y=b_range, colorscale='Viridis')])
    fig3d.update_layout(title="Local Loss Surface", height=400, margin=dict(l=0, r=0, b=0, t=40))
    st.plotly_chart(fig3d, use_container_width=True)