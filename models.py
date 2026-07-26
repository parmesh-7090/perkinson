# models.py

import joblib
import logging
import numpy as np
import pandas as pd
from typing import Tuple, Dict

from config import AppConfig
from errors import ModelLoadError

log = logging.getLogger('voicepd')

class ModelManager:
    """Handles loading and performing ensemble predictions with the trained models."""
    
    def __init__(self):
        self.lgb_model = None
        self.svm_model = None
        self.rf_model = None
        self.svm_scaler = None
        self.load_models()

    def load_models(self):
        """Loads the trained models and scaler from disk. Raises ModelLoadError on failure."""
        try:
            self.lgb_model = joblib.load(AppConfig.LGB_MODEL_PATH)
            self.rf_model = joblib.load(AppConfig.RF_MODEL_PATH)
            self.svm_model = joblib.load(AppConfig.SVM_MODEL_PATH)
            self.svm_scaler = joblib.load(AppConfig.SVM_SCALER_PATH)
            log.info("All models and scaler loaded successfully.")
        except FileNotFoundError as e:
            log.critical(f"FATAL: A required model file was not found: {e}.")
            raise ModelLoadError(f"Required model/scaler file not found: {e}")
        except Exception as e:
            log.critical(f"FATAL: Error loading model assets: {e}")
            raise ModelLoadError(f"Error loading model assets: {e}")
            
    def is_loaded(self) -> bool:
        """Check if all necessary assets are loaded."""
        return all([self.lgb_model, self.svm_model, self.rf_model, self.svm_scaler])

    def ensemble_predict(self, df_features: pd.DataFrame) -> Dict:
        """
        Performs ensemble prediction using majority vote from three models.
        Returns the final prediction label, risk score, and detailed confidence.
        """
        if not self.is_loaded():
             # Should be caught by the calling function but serves as a failsafe
             raise RuntimeError("Ensemble models are missing at prediction time.")

        X_test = df_features.copy()
        X_test_scaled = self.svm_scaler.transform(X_test)

        # Predictions and Probabilities
        y_pred_lgb = self.lgb_model.predict(X_test)[0]
        y_proba_lgb = self.lgb_model.predict_proba(X_test)[:, 1][0]

        y_pred_rf = self.rf_model.predict(X_test)[0]
        y_proba_rf = self.rf_model.predict_proba(X_test)[:, 1][0]
        
        y_pred_svm = self.svm_model.predict(X_test_scaled)[0]
        y_proba_svm = self.svm_model.predict_proba(X_test_scaled)[:, 1][0]
        
        # Majority Voting
        all_predictions = [y_pred_lgb, y_pred_svm, y_pred_rf]
        final_prediction = int(max(set(all_predictions), key=all_predictions.count))
        
        # Confidence Metrics
        all_probas = [y_proba_lgb, y_proba_svm, y_proba_rf]
        average_proba = np.mean(all_probas)
        agreement_count = all_predictions.count(final_prediction)
        
        winning_confidences = [
            p for pred, p in zip(all_predictions, all_probas) 
            if pred == final_prediction
        ]
        average_confidence = np.mean(winning_confidences) if winning_confidences else 0
        
        predicted_label = "Positive for Parkinson's Disease" if final_prediction == 1 else "Negative for Parkinson's Disease"
        risk_score = average_proba * 100
        
        return {
            'final_prediction_status': final_prediction,
            'prediction_label': predicted_label,
            'risk_score': risk_score,
            'details': {
                'basis': "Result determined by a majority vote from three machine learning models (LightGBM, SVM, Random Forest).",
                'agreement': f"{agreement_count} out of 3 models agreed on this outcome.",
                'confidence': f"{average_confidence:.1%}"
            }
        }