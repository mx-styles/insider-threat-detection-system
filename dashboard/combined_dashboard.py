import streamlit as st
import pandas as pd
import networkx as nx
from pyvis.network import Network
import os

DATA_DIR = 'data'

st.set_page_config(layout="wide")
st.title('AI-Powered Insider Threat Detection: Combined Dashboard')

# Load data
def load_all_data():
    features = pd.read_csv(os.path.join(DATA_DIR, 'merged_features.csv'))
    scores = pd.read_csv(os.path.join(DATA_DIR, 'anomaly_scores.csv'))
    file_access = pd.read_csv(os.path.join(DATA_DIR, 'file_access.csv'), parse_dates=['access_time'])
    usb_usage = pd.read_csv(os.path.join(DATA_DIR, 'usb_usage.csv'), parse_dates=['plug_time', 'unplug_time'])
    return features, scores, file_access, usb_usage

features, scores, file_access, usb_usage = load_all_data()
df = pd.merge(features, scores, on='user')

FEATURE_COLUMNS = [
    'mean_login_hour',
    'mean_logout_hour',
    'files_per_day',
    'usb_per_day',
    'emails_per_day',
    'out_of_session_access',
    'degree_centrality',
    'betweenness_centrality',
    'keyword_flag',
    'subject_len',
    'sentiment'
]
FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS if c in df.columns]

def compute_feature_stats(df, feature_cols):
    stats = {}
    for col in feature_cols:
        series = pd.to_numeric(df[col], errors='coerce')
        mean = series.mean()
        std = series.std(ddof=0)
        stats[col] = {'mean': mean, 'std': std if std and std > 0 else 1.0}
    return stats

def explain_user_row(user_row, feature_stats, top_n=3):
    scored = []
    for col, stat in feature_stats.items():
        value = user_row.get(col, None)
        if value is None or pd.isna(value):
            continue
        z = (float(value) - stat['mean']) / stat['std']
        scored.append((col, value, z))
    scored.sort(key=lambda x: abs(x[2]), reverse=True)
    return scored[:top_n]

# Prepare node attributes for graph
def get_node_attrs():
    attrs = {}
    for _, row in scores.iterrows():
        anomaly = max(row['isolation_forest'], row['oneclass_svm'], row['autoencoder'])
        red_team = row['is_red_team']
        attrs[row['user']] = {
            'anomaly': anomaly,
            'red_team': red_team,
            'high_risk': (anomaly > 1.0) or (red_team == 1)
        }
    return attrs
attrs = get_node_attrs()
feature_stats = compute_feature_stats(df, FEATURE_COLUMNS)

# Build full graph
def build_graph():
    G = nx.Graph()
    for _, row in file_access.iterrows():
        G.add_edge(row['user'], row['file'], type='access')
    for _, row in usb_usage.iterrows():
        G.add_edge(row['user'], row['device'], type='usb')
    return G
G = build_graph()

# At-risk subgraph
def get_at_risk_subgraph(G, attrs):
    high_risk_nodes = {n for n, v in attrs.items() if v['high_risk']}
    connected_nodes = set()
    for node in high_risk_nodes:
        connected_nodes.add(node)
        connected_nodes.update(G.neighbors(node))
    return G.subgraph(connected_nodes).copy()

# Tabs
anomaly_tab, user_tab, graph_tab, how_tab = st.tabs(["Anomaly Table", "User Detail", "At-Risk Graph", "How Does It Work?"])

with anomaly_tab:
    st.header('User Anomaly Scores')
    score_method = st.selectbox('Select Model', ['isolation_forest', 'oneclass_svm', 'autoencoder'], key='score_method')
    df['Red Team'] = df['is_red_team_x'].apply(lambda x: '🚩' if x == 1 else '') if 'is_red_team_x' in df.columns else df['is_red_team'].apply(lambda x: '🚩' if x == 1 else '')
    df['max_anomaly'] = df[['isolation_forest', 'oneclass_svm', 'autoencoder']].max(axis=1)
    red_team_col = 'is_red_team_x' if 'is_red_team_x' in df.columns else 'is_red_team'
    df['rank'] = df[score_method].rank(ascending=False)
    df_sorted = df.sort_values(score_method, ascending=False)
    cols = ['user', 'Red Team', score_method, 'rank'] + [c for c in df.columns if c not in ['user', score_method, 'rank', 'Red Team']]
    st.dataframe(df_sorted[cols], height=500)
    st.subheader('Top 5 Anomalous Users')
    top5 = df_sorted.head(5)
    st.bar_chart(top5.set_index('user')[score_method])

    st.subheader('Explanations for Flagged Users')
    flagged = df_sorted[(df_sorted['max_anomaly'] > 1.0) | (df_sorted[red_team_col] == 1)]
    if flagged.empty:
        st.info('No flagged users based on current thresholds.')
    else:
        explanation_rows = []
        for _, row in flagged.iterrows():
            top_features = explain_user_row(row, feature_stats, top_n=3)
            # Natural language explanation
            if top_features:
                reasons = []
                for name, value, z in top_features:
                    if abs(z) > 2:
                        level = "much higher than normal" if z > 0 else "much lower than normal"
                    elif abs(z) > 1:
                        level = "higher than normal" if z > 0 else "lower than normal"
                    else:
                        level = "close to normal"
                    reasons.append(f"{name.replace('_',' ').capitalize()} is {level} (value: {value:.2f})")
                nl_explanation = "; ".join(reasons)
            else:
                nl_explanation = "No strong feature drivers detected."
            drivers = ', '.join([f"{name} (z={z:.2f})" for name, _, z in top_features])
            explanation_rows.append({
                'user': row['user'],
                'Red Team': 'Yes' if row[red_team_col] == 1 else 'No',
                'max_anomaly': row['max_anomaly'],
                'top_drivers': drivers,
                'explanation': nl_explanation
            })
        st.dataframe(pd.DataFrame(explanation_rows), height=300)

with user_tab:
    st.header('User Detail')
    selected_user = st.selectbox('Select User', df_sorted['user'], key='user_detail')
    user_row = df_sorted[df_sorted['user'] == selected_user].iloc[0]
    st.write('**Red Team:**', '🚩' if user_row['Red Team'] else 'No')
    st.write('**Features:**')
    st.json({k: user_row[k] for k in ['mean_login_hour', 'mean_logout_hour', 'files_per_day', 'usb_per_day', 'emails_per_day', 'out_of_session_access', 'degree_centrality', 'betweenness_centrality', 'keyword_flag', 'subject_len', 'sentiment'] if k in user_row})
    st.write('**Anomaly Scores:**')
    st.json({k: user_row[k] for k in ['isolation_forest', 'oneclass_svm', 'autoencoder']})
    st.write('**Top Feature Drivers (z-score vs population):**')
    top_features = explain_user_row(user_row, feature_stats, top_n=5)
    if top_features:
        st.table(pd.DataFrame([
            {'feature': name, 'value': value, 'z_score': z}
            for name, value, z in top_features
        ]))
        # Add natural language explanation for user
        reasons = []
        for name, value, z in top_features:
            if abs(z) > 2:
                level = "much higher than normal" if z > 0 else "much lower than normal"
            elif abs(z) > 1:
                level = "higher than normal" if z > 0 else "lower than normal"
            else:
                level = "close to normal"
            reasons.append(f"{name.replace('_',' ').capitalize()} is {level} (value: {value:.2f})")
        nl_explanation = "; ".join(reasons)
        st.markdown(f"**Explanation:** {nl_explanation}")
    else:
        st.write('No feature drivers available.')

with graph_tab:
    st.header('At-Risk Nodes and Their Connections')
    subG = get_at_risk_subgraph(G, attrs)
    net = Network(height='900px', width='100%', notebook=False, bgcolor='#222222', font_color='white')
    net.barnes_hut(gravity=-2000, central_gravity=0.1, spring_length=200, spring_strength=0.01, damping=0.85, overlap=1)
    net.set_options('''
    var options = {
      "physics": {
        "enabled": true,
        "stabilization": {"enabled": true, "fit": true, "iterations": 2500, "updateInterval": 50},
        "barnesHut": {
          "gravitationalConstant": -2000,
          "centralGravity": 0.1,
          "springLength": 200,
          "springConstant": 0.01,
          "damping": 0.85,
          "avoidOverlap": 1
        }
      }
    }
    ''')
    for node in subG.nodes():
        if node in attrs:
            score = attrs[node]['anomaly']
            red = attrs[node]['red_team']
            color = 'red' if red else ('orange' if score > 1.5 else 'yellow' if score > 1.0 else 'lightblue')
            size = 30 if red else (20 if score > 1.5 else 15 if score > 1.0 else 10)
            title = f"User: {node}<br>Anomaly Score: {score:.2f}<br>Red Team: {'Yes' if red else 'No'}"
        elif str(node).startswith('file'):
            color = 'green'
            size = 8
            title = f"File: {node}"
        elif str(node).startswith('usb'):
            color = 'purple'
            size = 8
            title = f"Device: {node}"
        else:
            color = 'gray'
            size = 8
            title = str(node)
        net.add_node(node, label=str(node), color=color, size=size, title=title)
    for edge in subG.edges(data=True):
        net.add_edge(edge[0], edge[1], color='gray' if edge[2]['type']=='access' else 'purple')
    net.save_graph('dashboard/graph.html')
    st.components.v1.html(open('dashboard/graph.html', 'r', encoding='utf-8').read(), height=900, scrolling=False)

with how_tab:
    st.header('How Does It Work?')
    st.markdown('''
## System Overview
This system detects insider threats by analyzing user behavior, system access, and relationships using advanced machine learning and graph analysis techniques.

---

### 1. **Data Collection & Feature Engineering**
- **Collected Logs:** The system processes collected logs for user logins, file access, USB usage, and emails from real organizational activity.
- **Feature Engineering:** Extracts features such as:
    - Login/logout patterns (mean hours, frequency)
    - File/USB/email activity rates
    - Out-of-session file access
    - Graph centrality (degree, betweenness)
    - NLP features from email subjects (keyword flags, length)

---

### 2. **Anomaly Detection Algorithms**
- **Isolation Forest**
    - *Mathematics:* Randomly partitions data to isolate points. Anomalies are isolated faster (shorter average path length in trees).
    - *Computer Science:* Ensemble of binary trees; each tree splits on random features/values. The anomaly score is based on the average path length to isolate a sample.
- **One-Class SVM**
    - *Mathematics:* Finds a boundary in feature space that encloses most data (support vectors). Points outside are anomalies.
    - *Computer Science:* Uses kernel methods (e.g., RBF) to map data to high-dimensional space and find a maximal margin hyperplane.
- **Autoencoder**
    - *Mathematics:* Neural network learns to compress and reconstruct input. High reconstruction error indicates anomaly.
    - *Computer Science:* Trains a feedforward neural network (MLP) to minimize reconstruction loss (MSE) between input and output.

---

### 3. **Graph Analysis**
- **Entity Graph:** Users, files, and devices are nodes; edges represent access or usage.
- **Centrality Measures:**
    - *Degree Centrality:* Number of connections (activity level).
    - *Betweenness Centrality:* Frequency a node lies on shortest paths (potential for information flow/control).
- **At-Risk Subgraph:** Focuses on high-risk users and their direct connections for visualization and investigation.

---

### 4. **Explainability**
- **SHAP (SHapley Additive exPlanations):**
    - *Mathematics:* Based on cooperative game theory; attributes model output to each feature by averaging over all possible feature orderings.
    - *Computer Science:* Computes feature importances for each prediction, helping analysts understand why a user is flagged.
- **LIME (Local Interpretable Model-agnostic Explanations):**
    - *Mathematics:* Fits a simple, interpretable model locally around a prediction to approximate the complex model.
    - *Computer Science:* Perturbs input data and observes output changes to estimate feature influence (not supported for Isolation Forest, but available for other models).

---

### 5. **Dashboard & Visualization**
- **Streamlit:** Interactive web app for data exploration, anomaly review, and graph visualization.
- **PyVis/NetworkX:** Renders interactive network graphs for at-risk nodes and their relationships.

---

### 6. **Red Team Data**
- Includes malicious behaviors (after-hours access, mass downloads, suspicious USB usage) to test detection capability.

---

## Summary
This system combines unsupervised machine learning, graph theory, and explainable AI to provide a robust, interpretable approach to insider threat detection.
''') 