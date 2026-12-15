import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from lazypredict.Supervised import LazyClassifier
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, roc_curve, auc,
                              precision_recall_curve, average_precision_score)
import joblib
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from utils import (BASE_DIR, get_extended_features,
                   PIC50_ACTIVE_THRESHOLD, PIC50_INACTIVE_THRESHOLD,
                   apply_academic_style, C_HITS, C_KNOWN, C_LINE, C_DECOY)

base_dir   = str(BASE_DIR) + "/"
input_csv  = str(BASE_DIR / "PDE10A_Cleaned_pIC50.csv")
apply_academic_style()

#%%
# ==========================================
# STEP 1: Load Data & Define Target
# ==========================================
print("Loading cleaned dataset...")
df = pd.read_csv(input_csv)

# Strict binary classification: drop intermediates (7.0 < pIC50 < 8.0)
df = df[(df['pIC50'] >= PIC50_ACTIVE_THRESHOLD) | (df['pIC50'] <= PIC50_INACTIVE_THRESHOLD)].copy()
df['Target'] = np.where(df['pIC50'] >= PIC50_ACTIVE_THRESHOLD, 1, 0)
print(f"Dataset: {len(df)} molecules  |  Actives: {df['Target'].sum()}  |  Inactives: {len(df) - df['Target'].sum()}")

#%%
# ==========================================
# STEP 2: Extended Feature Vectors
# ==========================================
print("Calculating extended feature vectors (ECFP4 + ECFP6 + MACCS + 2D descriptors)...")
N_FEATURES = 4269

X_list = df['canonical_smiles'].apply(get_extended_features).tolist()
X = pd.DataFrame(X_list, columns=[f'feat_{i}' for i in range(N_FEATURES)])
y = df['Target'].reset_index(drop=True)

valid_idx = X.dropna().index
X = X.loc[valid_idx].reset_index(drop=True)
y = y.loc[valid_idx].reset_index(drop=True)

print(f"Feature matrix: {X.shape[0]} molecules × {X.shape[1]} features")

#%%
# ==========================================
# STEP 3: 5-Fold Cross-Validation Benchmark
# ==========================================
print("\nRunning 5-fold stratified cross-validation (default params)...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

base_models = [
    ("ExtraTrees", ExtraTreesClassifier(n_estimators=200, random_state=42)),
    ("XGBoost",    XGBClassifier(n_estimators=200, learning_rate=0.1,
                                  eval_metric='logloss', random_state=42)),
    ("LightGBM",   LGBMClassifier(n_estimators=200, learning_rate=0.1,
                                   verbose=-1, random_state=42)),
]
for name, model in base_models:
    aucs = cross_val_score(model, X, y, cv=skf, scoring='roc_auc', n_jobs=-1)
    print(f"  {name:<14}: AUC = {aucs.mean():.4f} ± {aucs.std():.4f}")

#%%
# ==========================================
# STEP 4: Train/Test Split for LazyPredict & Optuna
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

#%%
# ==========================================
# STEP 5: LazyPredict Benchmark
# ==========================================
print("\nRunning LazyPredict to evaluate model architectures...")
clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None, predictions=True)
models_summary, _ = clf.fit(X_train, X_test, y_train, y_test)

top_models = models_summary.sort_values(by='F1 Score', ascending=False).head(15)
n_models   = len(top_models)
cmap       = plt.cm.Blues

fig, ax = plt.subplots(figsize=(5.5, 4.5))
y_pos   = np.arange(n_models)
colors  = [cmap(0.35 + 0.55 * (1 - i / max(n_models - 1, 1))) for i in range(n_models)]
bars    = ax.barh(y_pos[::-1], top_models['F1 Score'].values,
                  color=colors, height=0.65, linewidth=0)

for bar, score in zip(bars, top_models['F1 Score'].values):
    x_text = bar.get_width() - 0.015 if bar.get_width() > 0.12 else bar.get_width() + 0.005
    ha     = 'right' if bar.get_width() > 0.12 else 'left'
    color  = 'white' if bar.get_width() > 0.12 else '#333333'
    ax.text(x_text, bar.get_y() + bar.get_height() / 2,
            f'{score:.3f}', va='center', ha=ha, fontsize=7.5, color=color)

ax.set_yticks(y_pos[::-1])
ax.set_yticklabels(top_models.index, fontsize=7.5)
ax.set_xlabel('F1 score')
ax.set_title('Benchmark: top 15 classifiers (LazyPredict)')
ax.set_xlim(0, 1.12)
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))

plt.tight_layout()
plt.savefig(f"{base_dir}03_LazyPredict_Results.png")
plt.show()
print("LazyPredict graph saved!")

#%%
# ==========================================
# STEP 6: Optuna Hyperparameter Tuning
# ==========================================
print("\nRunning Optuna hyperparameter tuning (50 trials per model)...")
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

def tune_extratrees(trial):
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 100, 500),
        'max_depth':         trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'random_state': 42,
    }
    scores = cross_val_score(
        ExtraTreesClassifier(**params), X_train, y_train,
        cv=inner_cv, scoring='roc_auc', n_jobs=-1
    )
    return scores.mean()

def tune_xgboost(trial):
    params = {
        'n_estimators':     trial.suggest_int('n_estimators', 100, 500),
        'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'max_depth':        trial.suggest_int('max_depth', 3, 10),
        'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'eval_metric': 'logloss', 'random_state': 42,
    }
    scores = cross_val_score(
        XGBClassifier(**params), X_train, y_train,
        cv=inner_cv, scoring='roc_auc', n_jobs=1
    )
    return scores.mean()

def tune_lgbm(trial):
    params = {
        'n_estimators':  trial.suggest_int('n_estimators', 100, 500),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'max_depth':     trial.suggest_int('max_depth', 3, 12),
        'num_leaves':    trial.suggest_int('num_leaves', 20, 150),
        'verbose': -1, 'random_state': 42,
    }
    scores = cross_val_score(
        LGBMClassifier(**params), X_train, y_train,
        cv=inner_cv, scoring='roc_auc', n_jobs=1
    )
    return scores.mean()

best_params = {}
for name, objective in [
    ('ExtraTrees', tune_extratrees),
    ('XGBoost',    tune_xgboost),
    ('LightGBM',   tune_lgbm),
]:
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=50, show_progress_bar=True)
    best_params[name] = study.best_params
    print(f"  {name:<14}: best AUC = {study.best_value:.4f} | params = {study.best_params}")

#%%
# ==========================================
# STEP 7: Build & Train the Jury Model
# ==========================================
print("\nAssembling the Jury Model with tuned hyperparameters...")

model_et = ExtraTreesClassifier(
    **best_params['ExtraTrees'], random_state=42
)
model_xgb = XGBClassifier(
    **best_params['XGBoost'], eval_metric='logloss', random_state=42
)
model_lgbm = LGBMClassifier(
    **best_params['LightGBM'], verbose=-1, random_state=42
)

jury = VotingClassifier(
    estimators=[('ExtraTrees', model_et), ('XGBoost', model_xgb), ('LightGBM', model_lgbm)],
    voting='soft'
)

print("Training the Jury Model on the training set...")
jury.fit(X_train, y_train)

print("Evaluating on the held-out test set...")
y_pred       = jury.predict(X_test)
y_pred_proba = jury.predict_proba(X_test)[:, 1]

print("\n--- Final Jury Model Performance ---")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC  : {roc_auc_score(y_test, y_pred_proba):.4f}")

#%%
# ==========================================
# STEP 8: Evaluation Visualizations
# ==========================================
print("\nGenerating evaluation graphs...")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc_val = auc(fpr, tpr)

precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba)
avg_prec    = average_precision_score(y_test, y_pred_proba)
baseline_pr = y_test.sum() / len(y_test)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
fig.subplots_adjust(wspace=0.38)

axes[0].plot(fpr, tpr, color=C_HITS, linewidth=1.6,
             label=f'Jury model (AUC = {roc_auc_val:.3f})')
axes[0].plot([0, 1], [0, 1], color='#AAAAAA', linewidth=0.9, linestyle='--',
             label='Random classifier')
axes[0].set_xlabel('False positive rate')
axes[0].set_ylabel('True positive rate')
axes[0].set_title('(a) ROC curve')
axes[0].legend(fontsize=7.5, handlelength=1.5)
axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1.02)
axes[0].xaxis.set_major_locator(ticker.MultipleLocator(0.25))
axes[0].yaxis.set_major_locator(ticker.MultipleLocator(0.25))

axes[1].plot(recall_vals, precision_vals, color=C_KNOWN, linewidth=1.6,
             label=f'Jury model (AP = {avg_prec:.3f})')
axes[1].axhline(baseline_pr, color='#AAAAAA', linewidth=0.9, linestyle='--',
                label=f'Random baseline ({baseline_pr:.2f})')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].set_title('(b) Precision–recall curve')
axes[1].legend(fontsize=7.5, handlelength=1.5)
axes[1].set_xlim(0, 1)
axes[1].set_ylim(0, 1.02)
axes[1].xaxis.set_major_locator(ticker.MultipleLocator(0.25))
axes[1].yaxis.set_major_locator(ticker.MultipleLocator(0.25))

plt.savefig(f"{base_dir}04_ROC_Curve.png")
plt.show()

cm      = confusion_matrix(y_test, y_pred)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(3.8, 3.2))
im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)

for i in range(2):
    for j in range(2):
        tc = 'white' if cm_norm[i, j] > 0.55 else '#222222'
        ax.text(j, i,
                f'{cm[i, j]:,}\n({cm_norm[i, j]*100:.1f}%)',
                ha='center', va='center', fontsize=9,
                color=tc, fontweight='bold')

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Predicted\nInactive', 'Predicted\nActive'], fontsize=8.5)
ax.set_yticklabels(['Actual\nInactive', 'Actual\nActive'], fontsize=8.5)
ax.set_title('Confusion matrix: Jury model')

cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.04)
cb.set_label('Proportion', fontsize=7.5)
cb.ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig(f"{base_dir}05_Confusion_Matrix.png")
plt.show()

joblib.dump(jury, f"{base_dir}Final_Jury_Model.pkl")
print(f"\nAll done! Model saved to {base_dir}Final_Jury_Model.pkl")
print(f"Model expects {jury.n_features_in_} input features.")
