import os
import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor
from tqdm import tqdm
import joblib
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from lifelines.utils import concordance_index
from sklearn.metrics import brier_score_loss
from sklearn.utils import resample
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

def compute_c_index_ci(durations, events, predicted, n_bootstraps=1000, alpha=0.05):
    indices = np.arange(len(durations))
    cindex_scores = []
    for _ in range(n_bootstraps):
        sample_idx = resample(indices, replace=True, n_samples=len(durations))
        cidx = concordance_index(durations[sample_idx], -predicted[sample_idx], events[sample_idx])
        cindex_scores.append(cidx)
    lower = np.percentile(cindex_scores, 100 * alpha / 2)
    upper = np.percentile(cindex_scores, 100 * (1 - alpha / 2))
    mean_cidx = np.mean(cindex_scores)
    return mean_cidx, (lower, upper)

def compute_brier_score(durations, events, predicted, t=10):
    observed = (durations <= t) & (events == 1)
    predicted_prob = (1 / (1 + np.exp(predicted)))
    return brier_score_loss(observed, predicted_prob)

def plot_decision_curve(durations, events, predicted, thresholds=np.linspace(0.01, 0.99, 50), name='test'):
    risk_scores = -predicted
    probs = (risk_scores - risk_scores.min()) / (risk_scores.max() - risk_scores.min())

    net_benefits = []
    n = len(durations)

    for pt in thresholds:
        tp = ((probs >= pt) & (events == 1)).sum()
        fp = ((probs >= pt) & (events == 0)).sum()
        net_benefit = tp / n - fp / n * pt / (1 - pt)
        net_benefits.append(net_benefit)

    net_benefits = np.array(net_benefits)
    if net_benefits.max() != 0:
        net_benefits = net_benefits / net_benefits.max()

    event_rate = events.mean()
    treat_all = np.array([event_rate - (1 - event_rate) * pt / (1 - pt) for pt in thresholds])
    treat_all = treat_all / treat_all.max()

    plt.figure(figsize=(8, 6))
    plt.plot(thresholds, net_benefits, label='DeepSurv model', color='blue')
    plt.plot(thresholds, [0]*len(thresholds), linestyle='--', label='Treat None', color='black')
    plt.plot(thresholds, treat_all, linestyle=':', label='Treat All', color='red')

    plt.xlabel("High Risk Threshold")
    plt.ylabel("Standardized Net Benefit")
    plt.title(f"Decision Curve Analysis - {name}")
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"DCA_plot_{name}.png")
    plt.close()



def evaluate_train_set(df, risk, name='Train'):
    durations = df['Time'].astype(np.float32).values
    events = df['Relapse'].astype(np.float32).values
    cidx, (ci_lo, ci_hi) = compute_c_index_ci(durations, events, risk)
    print(f"\n{name} C-index: {cidx:.4f} (95% CI: {ci_lo:.4f} - {ci_hi:.4f})")
    brier = compute_brier_score(durations, events, risk, t=10)
    print(f"{name} Brier Score (t=10): {brier:.4f}")
    plot_decision_curve(durations, events, risk, name=name.lower())
    return cidx



def extract_features_by_code(image_dirs, label_dirs, codes, suffixes):
    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.enableAllFeatures()

    settings = {
        'binWidth': 25,
        'resampledPixelSpacing': None,
        'interpolator': sitk.sitkBSpline,
        'padDistance': 10,
        'force2D': False,
        'force2Ddimension': 0,
        'voxelArrayShift': 300,
        'normalize': True,
        'normalizeScale': 100
    }

    for key, value in settings.items():
        extractor.settings[key] = value

    data = []
    failed_extractions = []

    for img_dir, lbl_dir, suf in zip(image_dirs, label_dirs, suffixes):
        for image_file in tqdm(os.listdir(img_dir), desc=f"Extracting from {img_dir}"):
            if not image_file.endswith('.nii.gz'):
                continue
            image_id = image_file[:4]
            code = image_id[1:]
            if code in codes:
                image_path = os.path.join(img_dir, image_file)
                label_file = f"{image_id}{suf}.nii.gz"
                label_path = os.path.join(lbl_dir, label_file)
                if os.path.exists(label_path):
                    try:
                        image = sitk.ReadImage(image_path)
                        label = sitk.ReadImage(label_path)

                        if np.sum(sitk.GetArrayFromImage(label)) < 10:
                            print(f"Warning: Very small ROI for {code}")
                            continue

                        features = extractor.execute(image, label)
                        feats = {k: v for k, v in features.items() if k.startswith('original')}
                        feats['Code'] = code
                        data.append(feats)
                    except Exception as e:
                        print(f"Failed to extract features for {code}: {e}")
                        failed_extractions.append(code)

    if failed_extractions:
        print(f"Failed extractions: {failed_extractions}")

    df = pd.DataFrame(data)
    df.set_index('Code', inplace=True)
    return df

def extract_with_cache(image_dirs, label_dirs, codes, suffixes, cache_path, set_name='Train'):
    if os.path.exists(cache_path):
        choice = input(f"{set_name} The feature file already exists：{cache_path}，Re-extract?（Y/N）: ").strip().upper()
        if choice != 'Y':
            print(f" Loading cached {set_name} feature...")
            return pd.read_pickle(cache_path)

    print(f"Start {set_name} feature...")
    features = extract_features_by_code(image_dirs, label_dirs, codes, suffixes)
    features.to_pickle(cache_path)
    return features


class AttentionLayer(nn.Module):
    def __init__(self, input_dim):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim // 4),
            nn.ReLU(),
            nn.Linear(input_dim // 4, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        weights = self.attention(x)
        return x * weights

class ResidualBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout_rate=0.3):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, input_dim),
            nn.BatchNorm1d(input_dim),
        )
        self.activation = nn.SELU()

    def forward(self, x):
        residual = x
        out = self.block(x)
        out += residual
        return self.activation(out)

class EnhancedDeepSurvANN(nn.Module):
    def __init__(self, input_dim, dropout_rate=0.3):
        super(EnhancedDeepSurvANN, self).__init__()

        self.attention = AttentionLayer(input_dim)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.SELU(),
            nn.Dropout(dropout_rate),
        )

        self.residual1 = ResidualBlock(256, 256, dropout_rate)
        self.residual2 = ResidualBlock(256, 256, dropout_rate)

        self.decoder = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.SELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = self.attention(x)
        x = self.encoder(x)
        x = self.residual1(x)
        x = self.residual2(x)
        return self.decoder(x)


def enhanced_cox_ph_loss(theta, durations, events, l2_reg=0.01):
    order = torch.argsort(durations, descending=True)
    theta = theta[order].reshape(-1)
    events = events[order]

    log_cum_risk = torch.logcumsumexp(theta, dim=0)
    cox_loss = -(theta - log_cum_risk) * events

    if events.sum() > 0:
        cox_loss = cox_loss.sum() / events.sum()
    else:
        cox_loss = cox_loss.mean()

    return cox_loss


def advanced_feature_preprocessing(train_data, n_features=100):
    radiomics_cols = [c for c in train_data.columns if c.startswith('original')]
    X_radiomics = train_data[radiomics_cols]
    y_duration = train_data['Time'].values
    y_event = train_data['Relapse'].values

    corr_matrix = X_radiomics.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_features = [column for column in upper_tri.columns if any(upper_tri[column] > 0.95)]
    X_radiomics = X_radiomics.drop(columns=high_corr_features)
    print(f"Removed {len(high_corr_features)} highly correlated features")

    from sklearn.feature_selection import VarianceThreshold
    var_selector = VarianceThreshold(threshold=0.01)
    X_radiomics = pd.DataFrame(
        var_selector.fit_transform(X_radiomics),
        columns=X_radiomics.columns[var_selector.get_support()],
        index=X_radiomics.index
    )

    from sklearn.feature_selection import SelectFromModel
    from sklearn.ensemble import RandomForestRegressor

    survival_target = y_duration * (2 * y_event - 1)
    rf_selector = SelectFromModel(
        RandomForestRegressor(n_estimators=100, random_state=42),
        max_features=min(n_features, len(X_radiomics.columns))
    )
    selected_features = X_radiomics.columns[rf_selector.fit(X_radiomics, survival_target).get_support()]
    print(f"Selected {len(selected_features)} features using Random Forest")

    return selected_features.tolist()


def train_with_validation(model, train_loader, val_X, val_duration, val_event, 
                         optimizer, scheduler, epochs=200, patience=20):
    model.train()
    best_val_cidx = 0
    patience_counter = 0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x_batch, t_batch, e_batch in train_loader:
            optimizer.zero_grad()
            theta = model(x_batch)
            loss = enhanced_cox_ph_loss(theta, t_batch, e_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        model.eval()
        with torch.no_grad():
            val_theta = model(torch.tensor(val_X, dtype=torch.float32))
            val_risk = val_theta.squeeze().numpy()
            val_cidx = concordance_index(val_duration, -val_risk, val_event)

        scheduler.step(avg_loss)

        if val_cidx > best_val_cidx:
            best_val_cidx = val_cidx
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Val C-index: {val_cidx:.4f}")

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return best_val_cidx
def evaluate_metrics(risk, durations, events, set_name='Test'):
    cidx = concordance_index(durations, -risk, events)
    boot = [concordance_index(*resample(durations, -risk, events)) for _ in range(1000)]
    lower, upper = np.percentile(boot, 2.5), np.percentile(boot, 97.5)
    print(f"{set_name} C-index: {cidx:.4f} (95% CI: {lower:.4f}-{upper:.4f})")
    brier = brier_score_loss(events, 1 / (1 + np.exp(risk)))
    print(f"{set_name} Brier Score: {brier:.4f}")

    fpr, tpr, thresholds = roc_curve(events, 1 / (1 + np.exp(-risk))) 
    roc_auc = auc(fpr, tpr)  
    print(f"{set_name} AUC: {roc_auc:.4f}")

    roc_data = pd.DataFrame({
        'False Positive Rate': fpr,
        'True Positive Rate': tpr,
        'Threshold': thresholds
    })
    roc_data.to_csv(f'Full_roc_curve_data_{set_name.lower()}.csv', index=False)

    plt.figure()
    plt.plot(fpr, tpr, color='b', label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {set_name}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f'roc_{set_name.lower()}.png')
    plt.close()

def main():
    image_dirs = [
        r'D:\AIEnv\resample2'
        r'D:\AIEnv\resample2R30',
        r'D:\AIEnv\resample2R45',
        r'D:\AIEnv\resample2R60'
    ]
    label_dirs = [
        r'D:\AIEnv\label2'
        r'D:\AIEnv\label2R30',
        r'D:\AIEnv\label2R45',
        r'D:\AIEnv\label2R60'
    ]
    suffixes = ['', '_R30', '_R45', '_R60']

    sheets = pd.read_excel('zzbanv4.xlsx', sheet_name=None)
    train_df = sheets['sheet1']
    test_df = sheets['sheet2']
    valid_df = sheets['sheet3']

    for df in [train_df, test_df, valid_df]:
        df['Code'] = df['Code'].astype(str).str.zfill(3)

    train_feats = extract_with_cache(image_dirs, label_dirs, train_df['Code'].tolist(), suffixes, 'train_features.pkl', 'Train')
    train_data = train_df.set_index('Code').join(train_feats, how='inner')
    selected_features = advanced_feature_preprocessing(train_data, n_features=80)


    pipeline = ColumnTransformer([
        ('radiomics', Pipeline([
            ('scaler', RobustScaler()), 
            ('pca', PCA(n_components=0.95))
        ]), selected_features),
         ('ggomam', OneHotEncoder(drop='first'), ['GGOMAM']), 
        ('fib', RobustScaler(), ['FIB'])                     
    ])
    

        

    X_train_full = pipeline.fit_transform(train_data)
    y_duration_full = train_data['Time'].astype(np.float32).values
    y_event_full = train_data['Relapse'].astype(np.float32).values

    time_quartiles = pd.qcut(y_duration_full, q=4, labels=False)
    stratify_labels = y_event_full * 4 + time_quartiles

    X_train, X_val, y_duration_train, y_duration_val, y_event_train, y_event_val = train_test_split(
        X_train_full, y_duration_full, y_event_full, 
        test_size=0.2, stratify=stratify_labels, random_state=42
    )

    train_dataset = SurvivalDataset(X_train, y_duration_train, y_event_train)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=True)

    models = []
    for i in range(3):
        print(f"\nTraining model {i+1}/3")
        model = EnhancedDeepSurvANN(input_dim=X_train.shape[1], dropout_rate=0.2 + i*0.1)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3 * (0.5 ** i), weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=15, min_lr=1e-6)

        best_val_cidx = train_with_validation(model, train_loader, X_val, y_duration_val, y_event_val,
                                              optimizer, scheduler, epochs=200, patience=25)
        models.append(model)
        print(f"Model {i+1} best validation C-index: {best_val_cidx:.4f}")

    def ensemble_predict(models, X):
        preds = [model.eval()(torch.tensor(X, dtype=torch.float32)).squeeze().detach().numpy() for model in models]
        return np.mean(preds, axis=0)

    train_risk = ensemble_predict(models, X_train_full)
    cidx_train = concordance_index(y_duration_full, -train_risk, y_event_full)

    train_data['risk_score'] = train_risk
    train_data.to_excel('enhanced_radiomics_risk_scores_train.xlsx')
    torch.save([model.state_dict() for model in models], 'ensemble_deepsurv_models.pth')
    joblib.dump(pipeline, 'enhanced_preprocessing_pipeline.pkl')
    joblib.dump(selected_features, 'selected_features.pkl')

    def evaluate_test_set(df, name, cache_path):
        print(f"\nEvaluating {name} set...")
        feats = extract_with_cache(image_dirs, label_dirs, df['Code'].tolist(), suffixes, cache_path, set_name=name)
        merged = df.set_index('Code').join(feats, how='inner')

        if len(merged) == 0:
            print(f"No valid samples found for {name} set")
            return

        durations = merged['Time'].astype(np.float32).values
        events = merged['Relapse'].astype(np.float32).values
        X = pipeline.transform(merged)

        risk = ensemble_predict(models, X)
        evaluate_metrics(risk, durations, events, name)
        merged['risk_score'] = risk
        cidx, (ci_lo, ci_hi) = compute_c_index_ci(durations, events, risk)
        print(f"{name} C-index: {cidx:.4f} (95% CI: {ci_lo:.4f} - {ci_hi:.4f})")

        brier = compute_brier_score(durations, events, risk, t=36)
        print(f"{name} Brier Score (t=36): {brier:.4f}")

        plot_decision_curve(durations, events, risk, name=name.lower())


        merged.to_excel(f'enhanced_radiomics_risk_scores_{name.lower()}.xlsx')

        return cidx

    train_cidx = evaluate_test_set(train_df, 'Train', 'train_features.pkl')
    test_cidx = evaluate_test_set(test_df, 'Test', 'test_features.pkl')
    val_cidx = evaluate_test_set(valid_df, 'Validation', 'valid_features.pkl')

    print(f"\n=== FinalReuslt ===")
    print(f"Train C-index: {cidx_train:.4f}")
    if test_cidx: print(f"Test C-index: {test_cidx:.4f}")
    if val_cidx: print(f"Validation C-index: {val_cidx:.4f}")

class SurvivalDataset(Dataset):
    def __init__(self, features, durations, events):
        self.x = torch.tensor(features, dtype=torch.float32)
        self.durations = torch.tensor(durations, dtype=torch.float32)
        self.events = torch.tensor(events, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.durations[idx], self.events[idx]

if __name__ == '__main__':
    main()
