"""
Churn Prediction Tool - Customer churn risk scoring using XGBoost
"""
from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np
from pathlib import Path
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import xgboost as xgb

from .base_tool import BaseTool, ToolResult
import config


class ChurnPredictionTool(BaseTool):
    """Tool for predicting customer churn probability"""

    # Default feature columns for Telco dataset
    TELCO_FEATURES = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents',
        'tenure', 'PhoneService', 'MultipleLines', 'InternetService',
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
        'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling',
        'PaymentMethod', 'MonthlyCharges', 'TotalCharges'
    ]

    def __init__(self, model_path: Optional[Path] = None):
        super().__init__(
            name="predict_churn",
            description="Predict customer churn probability using machine learning"
        )
        self.model_path = model_path or config.CHURN_MODEL_PATH
        self.model = None
        self.feature_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = None

    def _preprocess_telco_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess Telco churn dataset"""
        df = df.copy()

        # Handle TotalCharges (sometimes has spaces for new customers)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'] = df['TotalCharges'].fillna(0)

        # Encode categorical variables
        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_cols = [c for c in categorical_cols if c != 'customerID' and c != 'Churn']

        for col in categorical_cols:
            if col not in self.feature_encoders:
                self.feature_encoders[col] = LabelEncoder()
                df[col] = self.feature_encoders[col].fit_transform(df[col].astype(str))
            else:
                # Handle unseen categories
                df[col] = df[col].astype(str)
                known_classes = set(self.feature_encoders[col].classes_)
                df[col] = df[col].apply(
                    lambda x: x if x in known_classes else self.feature_encoders[col].classes_[0]
                )
                df[col] = self.feature_encoders[col].transform(df[col])

        return df

    def train(
        self,
        df: pd.DataFrame,
        target_col: str = 'Churn',
        feature_cols: Optional[List[str]] = None,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Train churn prediction model

        Args:
            df: Training data with features and target
            target_col: Name of target column
            feature_cols: List of feature columns (default: TELCO_FEATURES)
            test_size: Proportion for test split
            random_state: Random seed

        Returns:
            Dictionary with training metrics
        """
        # Preprocess data
        df = self._preprocess_telco_data(df)

        # Set feature columns
        self.feature_columns = feature_cols or [
            c for c in self.TELCO_FEATURES if c in df.columns
        ]

        # Prepare target
        if df[target_col].dtype == 'object':
            df[target_col] = (df[target_col] == 'Yes').astype(int)

        # Split data
        X = df[self.feature_columns]
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train XGBoost model
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state,
            eval_metric='auc'
        )

        self.model.fit(X_train_scaled, y_train)

        # Evaluate
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        auc = roc_auc_score(y_test, y_pred_proba)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)

        # Save model
        self.save_model()

        return {
            'auc': auc,
            'accuracy': report['accuracy'],
            'precision': report['1']['precision'],
            'recall': report['1']['recall'],
            'f1': report['1']['f1-score'],
            'confusion_matrix': cm.tolist(),
            'train_size': len(X_train),
            'test_size': len(X_test)
        }

    def save_model(self):
        """Save model to disk"""
        if self.model:
            self.model.save_model(str(self.model_path))

            # Save metadata
            metadata = {
                'feature_columns': self.feature_columns,
                'encoders': {k: list(v.classes_) for k, v in self.feature_encoders.items()},
                'scaler_mean': self.scaler.mean_.tolist() if hasattr(self.scaler, 'mean_') else None,
                'scaler_scale': self.scaler.scale_.tolist() if hasattr(self.scaler, 'scale_') else None
            }
            with open(str(self.model_path).replace('.json', '_metadata.json'), 'w') as f:
                json.dump(metadata, f)

    def load_model(self):
        """Load model from disk"""
        if self.model_path.exists():
            self.model = xgb.XGBClassifier()
            self.model.load_model(str(self.model_path))

            # Load metadata
            metadata_path = str(self.model_path).replace('.json', '_metadata.json')
            if Path(metadata_path).exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    self.feature_columns = metadata['feature_columns']
                    for col, classes in metadata['encoders'].items():
                        self.feature_encoders[col] = LabelEncoder()
                        self.feature_encoders[col].classes_ = np.array(classes)
                    if metadata['scaler_mean']:
                        self.scaler.mean_ = np.array(metadata['scaler_mean'])
                        self.scaler.scale_ = np.array(metadata['scaler_scale'])

    def execute(
        self,
        data: Optional[pd.DataFrame] = None,
        threshold: float = 0.7,
        customer_ids: Optional[List] = None,
        return_all: bool = False
    ) -> ToolResult:
        """
        Predict churn probability for customers

        Args:
            data: Customer data DataFrame
            threshold: Probability threshold for high-risk classification
            customer_ids: Optional list of specific customer IDs to predict
            return_all: If True, return predictions for all customers

        Returns:
            ToolResult with churn predictions
        """
        try:
            # Load model if not loaded
            if self.model is None:
                self.load_model()

            if self.model is None:
                return ToolResult(
                    success=False,
                    data=None,
                    message="No trained model available. Please train the model first."
                )

            if data is None:
                # Try to load telco data from database automatically
                try:
                    from sqlalchemy import create_engine
                    import config
                    engine = create_engine(config.DATABASE_URL)
                    data = pd.read_sql("SELECT * FROM customers_telco", engine)
                    if len(data) == 0:
                        return ToolResult(
                            success=False,
                            data=None,
                            message="No customer data found in database. Please load telco data first."
                        )
                except Exception as db_error:
                    return ToolResult(
                        success=False,
                        data=None,
                        message=f"Customer data must be provided. Auto-load failed: {db_error}"
                    )

            # Filter by customer IDs if provided
            customer_id_col = 'customerID' if 'customerID' in data.columns else 'CustomerID'
            if customer_ids:
                data = data[data[customer_id_col].isin(customer_ids)]

            if len(data) == 0:
                return ToolResult(
                    success=False,
                    data=None,
                    message="No customers found"
                )

            # Preprocess
            df = self._preprocess_telco_data(data)

            # Ensure all feature columns exist
            missing_cols = [c for c in self.feature_columns if c not in df.columns]
            if missing_cols:
                return ToolResult(
                    success=False,
                    data=None,
                    message=f"Missing required columns: {missing_cols}"
                )

            # Get features
            X = df[self.feature_columns]

            # Scale
            X_scaled = self.scaler.transform(X)

            # Predict
            churn_proba = self.model.predict_proba(X_scaled)[:, 1]

            # Create results DataFrame
            results = pd.DataFrame({
                customer_id_col: data[customer_id_col].values,
                'churn_probability': churn_proba,
                'risk_level': pd.cut(
                    churn_proba,
                    bins=[0, 0.3, 0.5, 0.7, 1.0],
                    labels=['Low', 'Medium', 'High', 'Critical']
                )
            })

            # Filter by threshold
            high_risk = results[results['churn_probability'] >= threshold]

            if return_all:
                output = results.sort_values('churn_probability', ascending=False)
            else:
                output = high_risk.sort_values('churn_probability', ascending=False)

            # Summary statistics
            risk_distribution = results['risk_level'].value_counts().to_dict()

            message = (
                f"Analyzed {len(results)} customers. "
                f"Found {len(high_risk)} high-risk customers (threshold: {threshold}). "
                f"Showing top {len(output)} highest-risk customers. "
                f"Risk distribution: {risk_distribution}"
            )

            return ToolResult(
                success=True,
                data=output,
                message=message,
                metadata={
                    'total_customers': len(results),
                    'high_risk_count': len(high_risk),
                    'threshold': threshold,
                    'risk_distribution': risk_distribution,
                    'avg_churn_probability': float(results['churn_probability'].mean())
                }
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                message=f"Churn prediction failed: {str(e)}"
            )

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "data": {
                    "type": "object",
                    "description": "Customer data DataFrame"
                },
                "threshold": {
                    "type": "number",
                    "description": "Probability threshold for high-risk (default: 0.7)",
                    "default": 0.7
                },
                "customer_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of customer IDs to predict"
                },
                "return_all": {
                    "type": "boolean",
                    "description": "Return predictions for all customers",
                    "default": False
                }
            },
            "required": []
        }
