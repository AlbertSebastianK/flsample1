# fl_simulator.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
import pandas as pd
import io
import random
from copy import deepcopy

# ------------------------------
# Neural Network Model
# ------------------------------
class SimpleNet(nn.Module):
    def __init__(self, input_dim=5, num_classes=2):
        super(SimpleNet, self).__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)

# ------------------------------
# Train one client's local model
# ------------------------------
def train_local_model(X, y, lr=0.1, epochs=5, use_dp=False, noise_level=0.1):
    model = SimpleNet(input_dim=X.shape[1], num_classes=len(np.unique(y)))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    x_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        outputs = model(x_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()

        if use_dp:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad += torch.randn_like(param.grad) * noise_level

        optimizer.step()

    return model.state_dict(), model

# ------------------------------
# Average client models (simple parameter-wise average)
# ------------------------------
def average_models(state_dicts):
    avg = {}
    keys = state_dicts[0].keys()
    for k in keys:
        stacked = torch.stack([sd[k].float() for sd in state_dicts], dim=0)
        avg[k] = torch.mean(stacked, dim=0)
    return avg

# ------------------------------
# Evaluate a model on test data
# ------------------------------
def evaluate_state(state_dict, X_test, y_test):
    model = SimpleNet(input_dim=X_test.shape[1], num_classes=len(np.unique(y_test)))
    model.load_state_dict(state_dict)
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(X_test, dtype=torch.float32)
        outputs = model(x_tensor)
        _, pred = torch.max(outputs, 1)
        acc = accuracy_score(y_test, pred.numpy())
    return acc

# ------------------------------
# Streamlit UI + Logic
# ------------------------------
st.set_page_config(page_title="FL phase 1", layout="wide")
st.title("Federated Learning phase 1")

# Sidebar controls
st.sidebar.header("Simulation Controls")
num_clients = st.sidebar.slider("Number of clients", min_value=2, max_value=10, value=3, step=1)
data_per_client = st.sidebar.slider("Samples per client", 50, 1000, 100, step=50)
learning_rate = st.sidebar.slider("Learning rate", 0.001, 1.0, 0.1, step=0.001)
local_epochs = st.sidebar.slider("Local epochs per round", 1, 10, 5)
noise_level = st.sidebar.slider("DP noise level (stddev)", 0.0, 1.0, 0.1)
dp_enabled = st.sidebar.checkbox("Enable Differential Privacy (add noise)", False)
dropout_rate = st.sidebar.slider("Client dropout probability per round", 0.0, 0.9, 0.3, step=0.05)
random_seed = st.sidebar.number_input("Random seed (reproducible)", value=42, step=1)

st.sidebar.markdown("---")
if st.sidebar.button("Reset simulation"):
    st.session_state.clear()

# Initialize session state
if "inited" not in st.session_state:
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    st.session_state.inited = True
    st.session_state.round = 0
    st.session_state.global_state = SimpleNet().state_dict()
    st.session_state.history = []            # global accuracy history
    st.session_state.per_client_history = [] # list of per-round lists (client acc or None)
    # Generate initial client data and test set
    client_data = []
    for i in range(num_clients):
        X, y = make_classification(n_samples=data_per_client, n_features=5, n_classes=2, random_state=100 + i)
        client_data.append((X, y))
    st.session_state.client_data = client_data
    X_all, y_all = make_classification(n_samples=500, n_features=5, n_classes=2, random_state=999)
    # Use 40% as test set
    split = int(len(X_all) * 0.6)
    st.session_state.X_test = X_all[split:]
    st.session_state.y_test = y_all[split:]

# If user changed number of clients / data per client, reinit client data (but keep history)
# We'll only regenerate client_data when the slider is moved and user clicks "Regenerate client data"
def regenerate_client_data():
    random.seed(random_seed)
    np.random.seed(random_seed)
    client_data = []
    for i in range(num_clients):
        X, y = make_classification(n_samples=data_per_client, n_features=5, n_classes=2, random_state=100 + i)
        client_data.append((X, y))
    st.session_state.client_data = client_data
    st.success("Client data regenerated.")

st.sidebar.button("Regenerate client data", on_click=regenerate_client_data)

# Main controls
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Actions")
    if st.button("Train 1 federated round"):
        # perform one federated round
        selected_clients = list(range(num_clients))
        random.shuffle(selected_clients)
        client_state_dicts = []
        per_client_accs = []
        participated_count = 0

        for i in range(num_clients):
            # dropout simulation
            if random.random() < dropout_rate:
                per_client_accs.append(None)  # client dropped
                continue

            X, y = st.session_state.client_data[i]
            sd, local_model = train_local_model(X, y, lr=learning_rate, epochs=local_epochs, use_dp=dp_enabled, noise_level=noise_level)
            client_state_dicts.append(sd)
            # evaluate local model on global test set for per-client stat
            acc_local = evaluate_state(sd, st.session_state.X_test, st.session_state.y_test)
            per_client_accs.append(acc_local)
            participated_count += 1

        if participated_count > 0:
            # aggregate
            avg_state = average_models(client_state_dicts)
            st.session_state.global_state = avg_state
            global_acc = evaluate_state(avg_state, st.session_state.X_test, st.session_state.y_test)
            st.session_state.history.append(global_acc)
            st.session_state.per_client_history.append(per_client_accs)
            st.session_state.round += 1
            st.success(f"Round {st.session_state.round} complete — Global accuracy: {global_acc:.3f} (participating clients: {participated_count}/{num_clients})")
        else:
            st.warning("All clients dropped out this round — no update performed.")

    if st.button("Train 5 rounds"):
        for _ in range(5):
            st.experimental_rerun()  # ensure button press triggers UI update (will stop loop here)
        # Note: For performance & responsiveness, prefer repeated clicks or implement a loop with progress bar.

    if st.button("Reset global model"):
        st.session_state.global_state = SimpleNet().state_dict()
        st.session_state.history = []
        st.session_state.per_client_history = []
        st.session_state.round = 0
        st.success("Global model and history reset.")

    st.write("---")
    st.write("Simulation info:")
    st.write(f"Rounds completed: **{st.session_state.round}**")
    st.write(f"Clients: **{num_clients}**, Samples/client: **{data_per_client}**")
    st.write(f"DP: **{dp_enabled}**, Noise std: **{noise_level}**, Dropout prob: **{dropout_rate}**")

with col2:
    st.subheader("Global accuracy")
    if st.session_state.history:
        st.line_chart(st.session_state.history)
    else:
        st.info("No rounds completed yet — press 'Train 1 federated round' to start.")

    st.write("---")
    st.subheader("Per-client accuracy (last rounds)")
    if st.session_state.per_client_history:
        # Build a DataFrame where rows are rounds and columns are clients
        table = pd.DataFrame(st.session_state.per_client_history)
        table.columns = [f"Client {i+1}" for i in range(num_clients)]
        # Replace None with NaN for display
        table = table.where(pd.notnull(table), None)
        st.dataframe(table)
    else:
        st.info("Per-client stats will appear after the first round.")

# Export / Download
st.markdown("---")
st.subheader("Export results")

col_a, col_b = st.columns(2)
with col_a:
    if st.session_state.history:
        df_export = pd.DataFrame({
            "round": list(range(1, len(st.session_state.history) + 1)),
            "global_accuracy": st.session_state.history
        })
        csv_bytes = df_export.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download accuracy CSV", csv_bytes, file_name="accuracy_history.csv", mime="text/csv")
    else:
        st.info("No accuracy history to export yet.")

with col_b:
    if st.session_state.history:
        fig, ax = plt.subplots()
        ax.plot(st.session_state.history, marker="o")
        ax.set_xlabel("Round")
        ax.set_ylabel("Global accuracy")
        ax.set_title("Global accuracy over rounds")
        ax.grid(True)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        st.download_button("📸 Download accuracy PNG", buf, file_name="accuracy_plot.png", mime="image/png")
    else:
        st.info("No plot to export yet.")

st.markdown("---")
st.caption("This is a local federated simulator . Use sliders in the sidebar to adjust DP noise, clients, learning rate, epochs and dropout.")
