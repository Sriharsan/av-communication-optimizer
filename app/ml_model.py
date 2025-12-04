import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier
import pickle
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WorkloadDistributor:
    def __init__(self, model_type='xgboost'):
        self.model_type = model_type
        
        if model_type == 'xgboost':
            self.model = XGBClassifier(
                n_estimators=500,
                max_depth=12,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                gamma=0.1,
                min_child_weight=3,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss',
                early_stopping_rounds=50
            )
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                bootstrap=True,
                random_state=42,
                n_jobs=-1,
                class_weight='balanced'
            )
        else:
            self.model = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=12,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42
            )
        
        self.is_trained = False
        self.feature_names = []
        self.training_history = []
        self.best_params = None
    
    def prepare_features(self, df):
        features = [
            'bandwidth_mbps', 'network_latency_ms', 'cpu_usage_percent', 
            'data_size_mb', 'computational_complexity', 
            'edge_cpu_available', 'edge_battery_level', 'edge_memory_mb',
            'network_quality_score', 'edge_health_score', 'workload_intensity',
            'time_difference_ratio', 'battery_cpu_interaction', 'latency_bandwidth_ratio'
        ]
        self.feature_names = features
        X = df[features].values
        return X, features
    
    def create_labels(self, df):
        y = (df['total_edge_time'] < df['total_cloud_time']).astype(int)
        return y
    
    def train(self, df, use_grid_search=False):
        logger.info(f'Starting model training with {self.model_type}...')
        X, _ = self.prepare_features(df)
        y = self.create_labels(df)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Grid Search for hyperparameter tuning (optional)
        if use_grid_search and self.model_type == 'xgboost':
            logger.info('Performing Grid Search for hyperparameter optimization...')
            param_grid = {
                'max_depth': [10, 12, 15],
                'learning_rate': [0.03, 0.05, 0.1],
                'n_estimators': [400, 500, 600]
            }
            grid = GridSearchCV(self.model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
            grid.fit(X_train, y_train)
            self.model = grid.best_estimator_
            self.best_params = grid.best_params_
            logger.info(f'Best parameters: {self.best_params}')
        else:
            # Cross-validation
            cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring='accuracy')
            logger.info(f'Cross-validation scores: {cv_scores}')
            logger.info(f'CV Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})')
            
            # Train with early stopping for XGBoost
            if self.model_type == 'xgboost':
                eval_set = [(X_test, y_test)]
                self.model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
            else:
                self.model.fit(X_train, y_train)
        
        # Predictions and metrics
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        conf_matrix = confusion_matrix(y_test, y_pred)
        class_report = classification_report(y_test, y_pred, digits=4)
        
        logger.info(f'Model accuracy: {accuracy:.4f}')
        logger.info(f'ROC-AUC Score: {roc_auc:.4f}')
        logger.info(f'Confusion Matrix:\\n{conf_matrix}')
        logger.info(f'Classification Report:\\n{class_report}')
        
        # Check for overfitting
        train_score = self.model.score(X_train, y_train)
        test_score = accuracy
        if train_score - test_score > 0.05:
            logger.warning(f'⚠️ Possible overfitting detected! Train: {train_score:.4f}, Test: {test_score:.4f}')
        else:
            logger.info(f'✅ Model generalization good. Train: {train_score:.4f}, Test: {test_score:.4f}')

        self.training_history.append({
            'timestamp': datetime.now(),
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'cv_mean': cv_scores.mean() if not use_grid_search else None,
            'samples': len(df),
            'model_type': self.model_type
        })
        
        self.is_trained = True
        return accuracy, X_test, y_test, y_pred
    
    def predict(self, df):
        if not self.is_trained:
            raise ValueError('Model not trained')
        X, _ = self.prepare_features(df)
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        return predictions, probabilities
    
    def get_feature_importance(self):
        if not self.is_trained:
            return None
        return dict(zip(self.feature_names, self.model.feature_importances_))
    
    def save_model(self, filepath='models/trained_model.pkl'):
        if not self.is_trained:
            raise ValueError('Cannot save untrained model')
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f'Model saved to {filepath}')
    
    @staticmethod
    def load_model(filepath='models/trained_model.pkl'):
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        logger.info(f'Model loaded from {filepath}')
        return model
