# config.py

import os

class AppConfig:
    """Centralized configuration for the Voice Analysis Application."""
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    STATIC_FOLDER = os.path.join(BASE_DIR, 'static')
    AUDIO_FOLDER = os.path.join(STATIC_FOLDER, 'audio')
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    LOG_DIR = os.path.join(BASE_DIR, 'logs')

    # Paths for the ensemble models and the SVM scaler
    LGB_MODEL_PATH = os.path.join(BASE_DIR, 'models/lightgbm_model.pkl')
    SVM_MODEL_PATH = os.path.join(BASE_DIR, 'models/svm_model.pkl')
    RF_MODEL_PATH = os.path.join(BASE_DIR, 'models/random_forest_model.pkl')
    SVM_SCALER_PATH = os.path.join(BASE_DIR, 'models/svm_scaler.pkl')

    # Ensure directories exist
    os.makedirs(AUDIO_FOLDER, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # Feature List
    FEATURE_COLS = [
        'PPE', 'DFA', 'RPDE', 'numPulses', 'numPeriodsPulses',
        'meanPeriodPulses', 'stdDevPeriodPulses', 'locPctJitter', 'rapJitter',
        'ppq5Jitter', 'ddpJitter', 'locShimmer', 'apq3Shimmer', 'apq5Shimmer',
        'apq11Shimmer', 'ddaShimmer', 'minIntensity', 'maxIntensity',
        'meanIntensity', 'meanAutoCorrHarmonicity',
        'meanNoiseToHarmHarmonicity', 'meanHarmToNoiseHarmonicity', 'f1', 'f2',
        'f3', 'f4', 'mean_Log_energy', 'std_Log_energy', 'mean_MFCC_0th_coef',
        'mean_MFCC_1st_coef', 'mean_MFCC_2nd_coef', 'mean_MFCC_3rd_coef',
        'mean_MFCC_4th_coef', 'mean_MFCC_5th_coef', 'mean_MFCC_6th_coef',
        'std_MFCC_0th_coef', 'std_MFCC_1st_coef', 'std_MFCC_2nd_coef',
        'std_MFCC_3rd_coef', 'std_MFCC_4th_coef', 'std_MFCC_5th_coef',
        'std_MFCC_6th_coef', 'mean_delta_log_energy',
        'mean_delta_delta_log_energy', 'tqwt_energy_dec_1', 'tqwt_energy_dec_2',
        'tqwt_energy_dec_3', 'tqwt_entropy_shannon_dec_1',
        'tqwt_entropy_shannon_dec_2', 'tqwt_entropy_shannon_dec_3', 'gender'
    ]