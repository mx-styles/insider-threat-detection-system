import streamlit as st
import pandas as pd
import networkx as nx
from pyvis.network import Network
import os
import hmac
import hashlib
import json
from datetime import datetime, timezone

DATA_DIR = 'data'
APP_TITLE = 'AI-Powered Insider Threat Detection'
USER_STORE_PATH = os.path.join('.streamlit', 'users.json')
PBKDF2_ITERATIONS = 260000

st.set_page_config(layout="wide", initial_sidebar_state="collapsed")


def get_dashboard_credentials():
    default_username = os.getenv('DASHBOARD_USERNAME')
    default_password = os.getenv('DASHBOARD_PASSWORD')
    default_password_hash = os.getenv('DASHBOARD_PASSWORD_HASH')

    if 'auth' in st.secrets:
        auth = st.secrets['auth']
        username = auth.get('username', default_username)
        password = auth.get('password', default_password)
        password_hash = auth.get('password_hash', default_password_hash)
    else:
        username = st.secrets.get('DASHBOARD_USERNAME', default_username)
        password = st.secrets.get('DASHBOARD_PASSWORD', default_password)
        password_hash = st.secrets.get('DASHBOARD_PASSWORD_HASH', default_password_hash)

    using_fallback = not username or (not password and not password_hash)
    if using_fallback:
        username = 'admin'
        password = 'admin123'
        password_hash = None

    return str(username), (str(password) if password else None), (str(password_hash) if password_hash else None), using_fallback


def verify_password(entered_password, expected_password, expected_password_hash):
    if expected_password_hash:
        try:
            algorithm, iterations, salt_hex, hash_hex = expected_password_hash.split('$', 3)
            if algorithm != 'pbkdf2_sha256':
                return False
            derived = hashlib.pbkdf2_hmac(
                'sha256',
                entered_password.encode('utf-8'),
                bytes.fromhex(salt_hex),
                int(iterations)
            ).hex()
            return hmac.compare_digest(derived, hash_hex)
        except Exception:
            return False

    if expected_password is None:
        return False
    return hmac.compare_digest(entered_password, expected_password)


def hash_password(password, iterations=PBKDF2_ITERATIONS):
    salt = os.urandom(16)
    derived = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt,
        int(iterations)
    ).hex()
    return f"pbkdf2_sha256${int(iterations)}${salt.hex()}${derived}"


def load_user_store():
    if not os.path.exists(USER_STORE_PATH):
        return {}
    try:
        with open(USER_STORE_PATH, 'r', encoding='utf-8') as f:
            payload = json.load(f)
    except Exception:
        return {}

    users = payload.get('users', payload if isinstance(payload, dict) else {})
    normalized = {}
    for username, record in users.items():
        if not isinstance(record, dict):
            continue
        password_hash = record.get('password_hash')
        if not password_hash:
            continue
        normalized[str(username)] = {
            'password_hash': str(password_hash),
            'role': str(record.get('role', 'analyst')),
            'disabled': bool(record.get('disabled', False)),
            'created_at': str(record.get('created_at', '')),
            'updated_at': str(record.get('updated_at', '')),
        }
    return normalized


def save_user_store(users):
    os.makedirs(os.path.dirname(USER_STORE_PATH), exist_ok=True)
    payload = {'users': users}
    with open(USER_STORE_PATH, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)


def bootstrap_user_store():
    users = load_user_store()
    if users:
        return users

    username, password, password_hash, _ = get_dashboard_credentials()
    users = {
        username: {
            'password_hash': password_hash if password_hash else hash_password(password if password else 'admin123'),
            'role': 'admin',
            'disabled': False,
            'created_at': datetime.now(timezone.utc).isoformat(),
            'updated_at': datetime.now(timezone.utc).isoformat(),
        }
    }
    save_user_store(users)
    return users


def login_required():
    if st.session_state.get('authenticated', False):
        return True

    _, _, _, using_fallback = get_dashboard_credentials()
    users = bootstrap_user_store()

    left, center, right = st.columns([3, 2, 3])
    with center:
        st.markdown(
            """
            <style>
                div[data-testid="stForm"] {
                    border: 1px solid #2f2f2f;
                    border-radius: 10px;
                    padding: 0.75rem 1rem;
                    background-color: rgba(255, 255, 255, 0.02);
                }
                div[data-testid="stTextInput"] input {
                    font-size: 0.95rem;
                }
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<h2 style='text-align: center; margin-bottom: 0.2rem;'>{APP_TITLE}</h2>",
            unsafe_allow_html=True,
        )
        st.subheader('Login Required')
        with st.form('login_form'):
            username = st.text_input('Username')
            password = st.text_input('Password', type='password')
            submitted = st.form_submit_button('Login', type='primary', use_container_width=True)

    if submitted:
        entered_username = username.strip()
        user_record = users.get(entered_username)
        valid_username = user_record is not None and not user_record.get('disabled', False)
        valid_password = False
        if valid_username:
            valid_password = verify_password(password, None, user_record.get('password_hash'))

        if valid_username and valid_password:
            st.session_state['authenticated'] = True
            st.session_state['username'] = entered_username
            st.session_state['role'] = user_record.get('role', 'analyst')
            st.rerun()
        else:
            st.error('Invalid username or password.')

    if using_fallback:
        st.warning('Using default dashboard credentials (`admin` / `admin123`). Set `auth.username` and `auth.password_hash` in Streamlit secrets.')

    st.stop()


login_required()
st.title(APP_TITLE)

with st.sidebar:
    st.success(f"Logged in as: {st.session_state.get('username', 'user')}")
    st.caption(f"Role: {st.session_state.get('role', 'analyst')}")

    if st.button('Logout', use_container_width=True):
        st.session_state['authenticated'] = False
        st.session_state.pop('username', None)
        st.session_state.pop('role', None)
        st.rerun()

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
anomaly_tab, user_tab, graph_tab, how_tab, management_tab = st.tabs(["Anomaly Table", "User Detail", "At-Risk Graph", "How Does It Work?", "User Management"])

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

with management_tab:
    st.header('User Management')
    if st.session_state.get('role') != 'admin':
        st.info('Only admins can manage users.')
    else:
        users = load_user_store()
        if not users:
            users = bootstrap_user_store()

        st.subheader('Current Users')
        user_rows = []
        for username, record in sorted(users.items()):
            user_rows.append({
                'username': username,
                'role': record.get('role', 'analyst'),
                'status': 'Disabled' if record.get('disabled', False) else 'Active',
                'updated_at': record.get('updated_at', ''),
            })
        st.dataframe(pd.DataFrame(user_rows), use_container_width=True)

        col_create, col_update = st.columns(2)

        with col_create:
            st.markdown('### Create User')
            with st.form('create_user_form_tab', clear_on_submit=True):
                new_username = st.text_input('New Username', key='new_user_name_tab')
                new_role = st.selectbox('Role', ['analyst', 'admin'], key='new_user_role_tab')
                new_password = st.text_input('Password', type='password', key='new_user_pwd_tab')
                confirm_password = st.text_input('Confirm Password', type='password', key='new_user_pwd_confirm_tab')
                create_submitted = st.form_submit_button('Create User', type='primary')

            if create_submitted:
                candidate = new_username.strip()
                if not candidate:
                    st.error('Username is required.')
                elif candidate in users:
                    st.error('Username already exists.')
                elif new_password != confirm_password:
                    st.error('Passwords do not match.')
                else:
                    users[candidate] = {
                        'password_hash': hash_password(new_password),
                        'role': new_role,
                        'disabled': False,
                        'created_at': datetime.now(timezone.utc).isoformat(),
                        'updated_at': datetime.now(timezone.utc).isoformat(),
                    }
                    save_user_store(users)
                    st.success(f'User "{candidate}" created.')
                    st.rerun()

        with col_update:
            st.markdown('### Update / Disable / Delete User')
            usernames = sorted(users.keys())
            target_user = st.selectbox('Select User', usernames, key='manage_target_user_tab')
            target_record = users[target_user]
            with st.form('update_user_form_tab'):
                updated_role = st.selectbox(
                    'Role',
                    ['analyst', 'admin'],
                    index=0 if target_record.get('role', 'analyst') == 'analyst' else 1,
                    key='updated_role_tab'
                )
                disabled = st.checkbox('Disable user', value=target_record.get('disabled', False), key='disable_user_tab')
                reset_password = st.text_input('New Password (optional)', type='password', key='reset_pwd_tab')
                reset_password_confirm = st.text_input('Confirm New Password', type='password', key='reset_pwd_confirm_tab')
                update_submitted = st.form_submit_button('Apply Changes', type='primary')

            if update_submitted:
                current_username = st.session_state.get('username')
                admin_count = sum(1 for _, rec in users.items() if rec.get('role', 'analyst') == 'admin' and not rec.get('disabled', False))

                if reset_password and reset_password != reset_password_confirm:
                    st.error('New passwords do not match.')
                elif target_user == current_username and disabled:
                    st.error('You cannot disable your current session user.')
                elif target_record.get('role') == 'admin' and updated_role != 'admin' and admin_count <= 1:
                    st.error('At least one active admin must remain.')
                elif target_record.get('role') == 'admin' and disabled and admin_count <= 1:
                    st.error('At least one active admin must remain.')
                else:
                    users[target_user]['role'] = updated_role
                    users[target_user]['disabled'] = disabled
                    if reset_password:
                        users[target_user]['password_hash'] = hash_password(reset_password)
                    users[target_user]['updated_at'] = datetime.now(timezone.utc).isoformat()
                    save_user_store(users)
                    if target_user == current_username:
                        st.session_state['role'] = updated_role
                    st.success(f'User "{target_user}" updated.')
                    st.rerun()

            if st.button('Delete Selected User', type='secondary', key='delete_user_btn_tab'):
                users = load_user_store()
                target_user = st.session_state.get('manage_target_user_tab')
                current_username = st.session_state.get('username')
                target_record = users.get(target_user)
                if not target_record:
                    st.error('Selected user not found.')
                elif target_user == current_username:
                    st.error('You cannot delete your current session user.')
                else:
                    admin_count = sum(1 for _, rec in users.items() if rec.get('role', 'analyst') == 'admin' and not rec.get('disabled', False))
                    if target_record.get('role') == 'admin' and admin_count <= 1:
                        st.error('At least one active admin must remain.')
                    else:
                        users.pop(target_user, None)
                        save_user_store(users)
                        st.success(f'User "{target_user}" deleted.')
                        st.rerun()
