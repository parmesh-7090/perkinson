# eda_utils.py

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io
import base64

# Import necessary machine learning components for the training simulation
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report, recall_score, accuracy_score
)
import joblib # Used for saving/loading the scaler in SVM training

# ============================================================
# DATA LOADING & PREPARATION (Simulating the notebook setup)
# ============================================================

# --- IMPORTANT ---
# This path must be updated to the actual location of your data file 
# in the backend environment. Assuming it's in a 'data' folder.
DATA_PATH = "data/main_traning_data.csv"

try:
    # Load and prepare data as done in the notebook
    df = pd.read_csv(DATA_PATH)
    data = df.drop(['id','is_duplicate'], inplace=False, axis=1) # The original notebook dropped 'is_duplicate' too, keeping 'class'
    
    # Check if 'class' column exists, otherwise assume the target is 'is_duplicate'
    # The training code uses 'class', so we'll rename 'is_duplicate' if 'class' isn't present
    if 'class' not in df.columns and 'is_duplicate' in df.columns:
         df = df.rename(columns={'is_duplicate': 'class'})
         data = df.drop(['id'], inplace=False, axis=1) # Keep 'class' after rename
    elif 'class' not in df.columns:
        # Fallback if neither expected target column is present
        raise ValueError("Target column 'class' or 'is_duplicate' not found in the dataset.")
        
    X = df.drop(['class'], axis=1)
    y = df['class']

    # Splitting data for the training simulation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )
    FEATURE_NAMES = list(X.columns)
    
except FileNotFoundError:
    print(f"ERROR: Data file not found at {DATA_PATH}. EDA functions will return errors.")
    df = pd.DataFrame()
    data = pd.DataFrame()
    FEATURE_NAMES = []
except Exception as e:
    print(f"ERROR during data loading/preparation: {e}")
    df = pd.DataFrame()
    data = pd.DataFrame()
    FEATURE_NAMES = []


# ============================================================
# EDA PLOT GENERATION FUNCTIONS
# ============================================================

def generate_data_info(df):
    """Generates the data.info() output as a string."""
    buffer = io.StringIO()
    df.info(buf=buffer)
    return buffer.getvalue()

def generate_describe_table(data):
    """Generates the interactive describe() table as a Plotly HTML div."""
    desc = data.describe().T.reset_index().round(3)
    
    fig = go.Figure(data=[go.Table(
        header=dict(values=list(desc.columns),
                    fill_color='#008080',  # primary color
                    font=dict(color='white', size=12),
                    align='left'),
        cells=dict(values=[desc[col] for col in desc.columns],
                   fill_color='#f0f8ff', # lavender equivalent
                   align='left'))
    ])
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        height=400
    )
    return fig.to_html(full_html=False, include_plotlyjs=True)

def generate_class_distribution_plot(data):
    """Generates the target class distribution plot."""
    if 'class' not in data.columns: return "Class column missing."
    
    counts = data['class'].value_counts().reset_index()
    counts.columns = ['class', 'count']
    
    fig = px.pie(counts, values='count', names='class',
                 title='Target Class Distribution',
                 color_discrete_sequence=px.colors.sequential.Viridis,
                 hole=.3)
    fig.update_traces(textinfo='percent+label')
    return fig.to_html(full_html=False, include_plotlyjs=False)

def generate_gender_distribution_plot(data):
    """Generates the gender distribution plot (assuming 'gender' is a column)."""
    if 'gender' not in data.columns: return "Gender column missing."
    
    counts = data['gender'].value_counts().reset_index()
    counts.columns = ['gender', 'count']
    
    # Map 0/1 to Male/Female if needed for better visualization
    counts['gender_label'] = counts['gender'].map({0: 'Male', 1: 'Female'})
    
    fig = px.bar(counts, x='gender_label', y='count',
                 title='Gender Distribution (0=Male, 1=Female)',
                 color='gender_label',
                 color_discrete_sequence=px.colors.sequential.Viridis)
    return fig.to_html(full_html=False, include_plotlyjs=False)

def generate_correlation_heatmap(data, top_n=10):
    """Generates a correlation heatmap of top N features with the target."""
    if 'class' not in data.columns: return "Class column missing."
    
    correlations = data.corr()['class'].abs().sort_values(ascending=False)
    top_features = correlations.index[1:top_n+1]
    
    # Include 'class' in the final correlation matrix
    cols_to_plot = list(top_features) + ['class']
    corr_matrix = data[cols_to_plot].corr()
    
    fig = px.imshow(corr_matrix, 
                    text_auto=".2f", 
                    aspect="auto",
                    color_continuous_scale=px.colors.sequential.Viridis,
                    title=f"Correlation Heatmap of Top {top_n} Features with Target")
    fig.update_layout(xaxis_nticks=len(cols_to_plot), yaxis_nticks=len(cols_to_plot))
    return fig.to_html(full_html=False, include_plotlyjs=False)

def generate_class_boxplots(data, top_n=4):
    """Generates a list of boxplots for the top N class-correlated features."""
    if 'class' not in data.columns: return ["Class column missing."]
    
    correlations = data.corr()['class'].abs().sort_values(ascending=False)
    top_features = correlations.index[1:top_n+1]
    
    plots = []
    for feature in top_features:
        fig = px.box(data, x='class', y=feature, color='class',
                     color_discrete_sequence=px.colors.sequential.Viridis,
                     title=f"Boxplot of {feature} by Class")
        plots.append(fig.to_html(full_html=False, include_plotlyjs=False))
        
    return plots


# ============================================================
# INTERACTIVE PLOT GENERATION FUNCTIONS
# ============================================================

def generate_univariate_plot(data, column):
    """Generates a Plotly histogram/bar chart for the selected column."""
    if column not in data.columns: return f"<p>Column '{column}' not found in data.</p>"
    
    col_data = data[column].dropna()
    
    if pd.api.types.is_numeric_dtype(col_data):
        fig = px.histogram(data, x=column, nbins=30, marginal="box",
                           color_discrete_sequence=px.colors.sequential.Viridis,
                           title=f"Histogram of {column} with Boxplot")
        fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
        return fig.to_html(full_html=False, include_plotlyjs=False)
    else:
        top_counts = col_data.value_counts().head(10)
        fig = px.bar(
            x=top_counts.index,
            y=top_counts.values,
            color=top_counts.values,
            color_continuous_scale='Viridis',
            title=f"Bar Chart of {column}",
            labels={'x': column, 'y': 'Count'}
        )
        fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
        return fig.to_html(full_html=False, include_plotlyjs=False)

def generate_bivariate_plot(data, x_col, y_col):
    """Generates a Plotly bivariate plot (Scatter, Box, or Heatmap) for the two selected columns."""
    if x_col not in data.columns or y_col not in data.columns:
        return f"<p>One or both columns ('{x_col}', '{y_col}') not found in data.</p>"
    if x_col == y_col:
        return "<p>⚠️ Please select two different columns for Bivariate Analysis.</p>"
        
    x_data, y_data = data[x_col], data[y_col]
    x_num = pd.api.types.is_numeric_dtype(x_data)
    y_num = pd.api.types.is_numeric_dtype(y_data)

    if x_num and y_num:
        # NUMERIC vs NUMERIC: Scatter plot
        corr = data[[x_col, y_col]].corr().iloc[0, 1].round(3)
        fig = px.scatter(data, x=x_col, y=y_col, trendline="ols",
                         color_discrete_sequence=px.colors.sequential.Viridis,
                         title=f"Scatter Plot of {x_col} vs {y_col} (Corr: {corr})")
    elif (x_num and not y_num) or (not x_num and y_num):
        # NUMERIC vs CATEGORICAL: Boxplot (Numeric on Y, Categorical on X)
        if not x_num: # Swap if X is categorical
            x_col, y_col = y_col, x_col
        fig = px.box(data, x=y_col, y=x_col, color=y_col,
                      color_discrete_sequence=px.colors.sequential.Viridis,
                      title=f"Boxplot of {x_col} across {y_col}")
    else:
        # CATEGORICAL vs CATEGORICAL: Heatmap (Contingency Table)
        cross_tab = pd.crosstab(data[x_col], data[y_col])
        fig = px.imshow(cross_tab, color_continuous_scale='Viridis',
                        title=f"Contingency Heatmap of {x_col} vs {y_col}")
                        
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig.to_html(full_html=False, include_plotlyjs=False)


# ============================================================
# TRAINING SIMULATION FUNCTIONS
# ============================================================

# Helper plotting functions for the training report
def plot_roc_curve(y_test, y_proba, model_name):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                             name=f'ROC (AUC={auc:.3f})', line=dict(color='#008080')))
    fig.add_shape(type='line', line=dict(dash='dash', color='#FF7F50'), x0=0, x1=1, y0=0, y1=1)
    fig.update_layout(title=f'{model_name} ROC Curve', xaxis_title='FPR', yaxis_title='TPR')
    return fig

def plot_confusion(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    # Ensure all labels are present for consistent plotting
    labels = sorted(list(np.unique(y_test)))
    
    fig = go.Figure(data=go.Heatmap(z=cm, 
                                    x=[f'Pred {l}' for l in labels], 
                                    y=[f'True {l}' for l in labels],
                                    colorscale='Viridis', 
                                    text=cm, 
                                    texttemplate="%{text}"))
    fig.update_layout(title=f'{model_name} Confusion Matrix')
    return fig

def plot_feature_importance(importances, feature_names, model_name):
    imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    imp_df = imp_df.sort_values('Importance', ascending=False).head(20)
    fig = go.Figure(go.Bar(
        x=imp_df['Importance'][::-1],
        y=imp_df['Feature'][::-1],
        orientation='h',
        marker=dict(color='#FF7F50') # accent color
    ))
    fig.update_layout(title=f'{model_name} Top 20 Feature Importances',
                      xaxis_title='Importance', yaxis_title='Feature')
    return fig

def run_model_training_simulation(model_name, n_estimators, max_depth, learning_rate, C, gamma):
    """
    Trains and evaluates the selected model with given hyperparameters.
    Returns the results report as an HTML string.
    """
    if df.empty:
        return "<p class='text-red-500'>Cannot run training simulation: Data not loaded.</p>"

    # Convert inputs
    n_estimators = int(n_estimators)
    max_depth = int(max_depth)
    learning_rate = float(learning_rate)
    C = float(C)
    gamma = float(gamma)

    # Output buffer for classification report
    report_buffer = io.StringIO()
    
    # 1. Train Model
    if model_name == 'LightGBM':
        model = lgb.LGBMClassifier(
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            objective='binary',
            random_state=42,
            verbose=-1 # Suppress output
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        importances = model.feature_importances_

    elif model_name == 'RandomForest':
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        importances = model.feature_importances_

    else:  # SVM
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Save scaler temporarily for cross-model consistency
        joblib.dump(scaler, 'svm_scaler_temp.pkl') 
        
        model = SVC(C=C, gamma=gamma, probability=True, random_state=42)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        # For SVM, permutation importance is the better approach, 
        # but for simplicity in this utility file, we use a zero array 
        # as a placeholder for models without native feature importance.
        importances = np.zeros(len(FEATURE_NAMES))
        
    # 2. Evaluate and Generate Report
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose().round(4)
    report_df_html = report_df.to_html(classes='min-w-full divide-y divide-gray-200 dark:divide-gray-700 bg-white dark:bg-card-dark text-text-primary-light dark:text-text-primary-dark', border=0)
    
    auc_score = roc_auc_score(y_test, y_proba)
    recall_score_val = recall_score(y_test, y_pred)
    accuracy_score_val = accuracy_score(y_test, y_pred)

    # 3. Generate Plots
    roc_plot_html = plot_roc_curve(y_test, y_proba, model_name).to_html(full_html=False, include_plotlyjs=False)
    conf_plot_html = plot_confusion(y_test, y_pred, model_name).to_html(full_html=False, include_plotlyjs=False)
    
    # Feature importance plot only for models with importance
    if model_name != 'SVM' and np.sum(importances) > 0:
        feat_imp_html = plot_feature_importance(importances, FEATURE_NAMES, model_name).to_html(full_html=False, include_plotlyjs=False)
    else:
        feat_imp_html = f"<p class='text-center py-4 text-text-secondary-light dark:text-text-secondary-dark'>Feature Importance is not natively available for {model_name} or was zero.</p>"
    
    # 4. Construct Final HTML Report
    html_output = f"""
    <div class="space-y-6">
        <h3 class="text-xl font-bold text-accent">✅ Training Complete: {model_name}</h3>
        
        <div class="grid grid-cols-1 md:grid-cols-3 gap-4 text-center">
            <div class="p-4 bg-gray-100 dark:bg-card-dark rounded-lg">
                <p class="text-xs font-semibold text-text-secondary-light dark:text-text-secondary-dark">AUC Score</p>
                <p class="text-2xl font-bold text-primary">{auc_score:.4f}</p>
            </div>
            <div class="p-4 bg-gray-100 dark:bg-card-dark rounded-lg">
                <p class="text-xs font-semibold text-text-secondary-light dark:text-text-secondary-dark">Recall (Sensitivity)</p>
                <p class="text-2xl font-bold text-primary">{recall_score_val:.4f}</p>
            </div>
            <div class="p-4 bg-gray-100 dark:bg-card-dark rounded-lg">
                <p class="text-xs font-semibold text-text-secondary-light dark:text-text-secondary-dark">Accuracy</p>
                <p class="text-2xl font-bold text-primary">{accuracy_score_val:.4f}</p>
            </div>
        </div>
        
        <h4 class="text-lg font-semibold mt-4">Classification Report</h4>
        <div class="overflow-x-auto">
            {report_df_html}
        </div>
        
        <h4 class="text-lg font-semibold mt-6">Evaluation Plots</h4>
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div class="plot-container">{roc_plot_html}</div>
            <div class="plot-container">{conf_plot_html}</div>
        </div>
        
        <h4 class="text-lg font-semibold mt-6">Feature Importance</h4>
        <div class="plot-container">{feat_imp_html}</div>
    </div>
    """
    return html_output

# ============================================================
# MAIN CONTENT AGGREGATOR
# ============================================================

def generate_eda_page_content():
    """Aggregates all static and initial dynamic content into a single dict."""
    if df.empty or data.empty:
        return {
            'error': "Data file not found or corrupted. Cannot run EDA or Training Simulation.",
            'dataset_shape': (0, 0),
            'features': [],
        }

    # Generate initial training simulation result (e.g., Random Forest default params)
    initial_training_html = run_model_training_simulation(
        'RandomForest', 200, 10, 0.1, 1.0, 0.1
    )
    
    # Get all features including 'class' for dropdowns
    all_features = list(data.columns)

    return {
        'error': None,
        'dataset_shape': df.shape,
        'features': [col for col in all_features if col != 'class'],
        'data_info': generate_data_info(data),
        'describe_table': generate_describe_table(data),
        'class_dist_plot': generate_class_distribution_plot(data),
        'gender_dist_plot': generate_gender_distribution_plot(data),
        'corr_heatmap': generate_correlation_heatmap(data),
        'boxplots': generate_class_boxplots(data),
        'training_process': initial_training_html
    }