# features.py

import os
import math
import tempfile
import logging

import librosa
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
from parselmouth.praat import call
from scipy.fft import fft, ifft
from scipy.signal import hilbert

from config import AppConfig # Import AppConfig class
from errors import FeatureExtractionError # Import the custom error class

log = logging.getLogger('voicepd')

# =============================================================================
# AUDIO FEATURE EXTRACTOR CLASS
# =============================================================================

class AudioFeatureExtractor:
    """
    A class to extract a comprehensive set of voice features from an audio file.
    """
    def __init__(self, Q=1, r=3, J=3, f0min=75, f0max=500):
        self.Q = Q
        self.r = r
        self.J = J
        self.f0min = f0min
        self.f0max = f0max
        self.columns = AppConfig.FEATURE_COLS # Get the feature list from AppConfig

    def _preprocess_audio(self, file_path):
        """
        Standardizes audio to 16kHz, mono, trims silence, normalizes, 
        and saves a temp WAV for Praat analysis.
        """
        temp_dir = tempfile.gettempdir()
        temp_file = os.path.join(temp_dir, "temp_processed_audio_praat.wav")
        
        y, sr = librosa.load(file_path, sr=16000, mono=True)
        # Check if the audio is essentially empty after loading
        if np.sum(np.abs(y)) < 1e-6:
             raise FeatureExtractionError("Audio file is empty or contains no detectable sound.")

        y, _ = librosa.effects.trim(y, top_db=30)
        y = librosa.util.normalize(y)
        # Pad to even length for TQWT/DFT
        if len(y) % 2 != 0: y = np.pad(y, (0, 1), mode='constant')
        
        sf.write(temp_file, y, sr, subtype="PCM_16")
        return temp_file, y, sr

    # --- TQWT Helper Methods ---
    def _unitary_dft(self, x):
        N = len(x)
        return fft(x) / math.sqrt(N)

    def _unitary_idft(self, X):
        N = len(X)
        return ifft(X) * math.sqrt(N)

    def _afb(self, X_freq, N0, N1):
        N = len(X_freq)
        P = (N - N1) // 2
        T = (N0 + N1 - N) // 2 - 1
        S = (N - N0) // 2

        if T < 0: return np.zeros(N0, dtype=complex), np.zeros(N1, dtype=complex)

        theta = np.zeros(T + 2)
        for k in range(1, T + 1): theta[k] = 0.5 * (1 + np.cos(k * np.pi / (T + 1))) * np.sqrt(2 - np.cos(k * np.pi / (T + 1)))

        V0 = np.zeros(N0, dtype=complex)
        V0[0] = X_freq[0]
        for k in range(1, P + 1):
            V0[k] = X_freq[k]
            V0[N0 - k] = X_freq[N - k]
        for k in range(1, T + 1):
            V0[P + k] = X_freq[P + k] * theta[k]
            V0[N0 - P - k] = X_freq[N - P - k] * theta[k]
        V0[N0 // 2] = 0.0

        V1 = np.zeros(N1, dtype=complex)
        V1[0] = 0.0
        for k in range(1, T + 1):
            V1[k] = X_freq[P + k] * theta[T + 1 - k]
            V1[N1 - k] = X_freq[N - P - k] * theta[T + 1 - k]
        for k in range(1, S + 1):
            V1[T + k] = X_freq[P + T + k]
            V1[N1 - T - k] = X_freq[N - P - T - k]
        V1[N1 // 2] = X_freq[N // 2]

        return V0, V1

    def _tqwt_forward(self, y):
        N = len(y)
        if N < 100: return []
        beta = 2 / (self.Q + 1)
        alpha = 1 - beta / self.r
        X = self._unitary_dft(y)
        details = []

        for j in range(1, self.J + 1):
            N0 = 2 * round(alpha ** j * N / 2)
            N1 = 2 * round(beta * alpha ** (j - 1) * N / 2)
            if N0 < 2 or N1 < 2: break
            
            try:
                X_low_freq, W_freq = self._afb(X, N0, N1)
                w = self._unitary_idft(W_freq).real
                details.append(w)
                X = self._unitary_idft(X_low_freq).real
            except ValueError: break
        
        return details

    # --- Feature Extraction Methods ---
    def extract_tqwt_features(self, y):
        details = self._tqwt_forward(y)
        features = {}
        total_energy = np.sum(y ** 2)
        for i, w in enumerate(details, 1):
            if i > 3: break
            energy = np.sum(w ** 2)
            features[f'tqwt_energy_dec_{i}'] = energy / total_energy if total_energy > 0 else 0.0
            
            W = self._unitary_dft(w)
            power = np.abs(W) ** 2
            p = power / np.sum(power) if np.sum(power) > 0 else np.ones(len(power)) / len(power)
            p = p[p > 0]
            entropy = -np.sum(p * np.log2(p)) if len(p) > 0 else 0.0
            features[f'tqwt_entropy_shannon_dec_{i}'] = entropy

        for i in range(1, 4):
            features.setdefault(f'tqwt_energy_dec_{i}', 0.0)
            features.setdefault(f'tqwt_entropy_shannon_dec_{i}', 0.0)
            
        return features

    def extract_jitter_shimmer(self, file_path, y, sr):
        period_floor = 1.0 / self.f0max
        period_ceiling = 1.0 / self.f0min
        features = {k: np.nan for k in [
            "locPctJitter", "rapJitter", "ppq5Jitter", "ddpJitter", "locShimmer", 
            "apq3Shimmer", "apq5Shimmer", "apq11Shimmer", "ddaShimmer", "numPulses", 
            "numPeriodsPulses", "meanPeriodPulses", "stdDevPeriodPulses"
        ]}
        try:
            snd = parselmouth.Sound(file_path)
            # Check for minimum duration required for Praat
            if snd.get_total_duration() < 0.1: 
                raise ValueError("Audio too short for Praat analysis (must be > 0.1s)") 
            
            pp = call(snd, "To PointProcess (periodic, cc)", self.f0min, self.f0max)
            
            num_pulses = call(pp, "Get number of points")
            num_periods = max(0, num_pulses - 1)
            
            features.update({
                "numPulses": num_pulses, "numPeriodsPulses": num_periods,
                "meanPeriodPulses": call([snd, pp], "Get mean period", 0, 0, period_floor, period_ceiling),
                "stdDevPeriodPulses": call([snd, pp], "Get stddev period", 0, 0, period_floor, period_ceiling),
                "locPctJitter": call([snd, pp], "Get jitter (local)", 0, 0, period_floor, period_ceiling),
                "rapJitter": call([snd, pp], "Get jitter (rap)", 0, 0, period_floor, period_ceiling),
                "ppq5Jitter": call([snd, pp], "Get jitter (ppq5)", 0, 0, period_floor, period_ceiling),
                "ddpJitter": call([snd, pp], "Get jitter (ddp)", 0, 0, period_floor, period_ceiling),
                "locShimmer": call([snd, pp], "Get shimmer (local)", 0, 0, period_floor, period_ceiling, 1.6),
                "apq3Shimmer": call([snd, pp], "Get shimmer (apq3)", 0, 0, period_floor, period_ceiling, 1.6),
                "apq5Shimmer": call([snd, pp], "Get shimmer (apq5)", 0, 0, period_floor, period_ceiling, 1.6),
                "apq11Shimmer": call([snd, pp], "Get shimmer (apq11)", 0, 0, period_floor, period_ceiling, 1.6),
                "ddaShimmer": call([snd, pp], "Get shimmer (dda)", 0, 0, period_floor, period_ceiling, 1.6),
            })
        except ValueError as e:
            # Catch the specific 'Audio too short' error and re-raise as critical
            raise FeatureExtractionError(f"Critical Praat error (Jitter/Shimmer): {e}") 
        except Exception as e:
            log.warning(f"Praat error in jitter/shimmer extraction: {e}. Using fallback values of 0.")
            features = {k: 0.0 for k in features}
        return features

    def extract_harmonicity_features(self, file_path):
        features = {k: np.nan for k in ["meanAutoCorrHarmonicity", "meanHarmToNoiseHarmonicity", "meanNoiseToHarmHarmonicity"]}
        try:
            snd = parselmouth.Sound(file_path)
            hc_ac = call(snd, "To Harmonicity (ac)", 0.01, self.f0min, 0.1, 4.5)
            hc_cc = call(snd, "To Harmonicity (cc)", 0.01, self.f0min, 0.1, 1.0)
            
            if not np.isnan(call(hc_ac, "Get mean", 0, 0)):
                 features["meanAutoCorrHarmonicity"] = call(hc_ac, "Get mean", 0, 0)
                 features["meanHarmToNoiseHarmonicity"] = call(hc_cc, "Get mean", 0, 0)
                 features["meanNoiseToHarmHarmonicity"] = -call(hc_cc, "Get mean", 0, 0)

        except Exception as e:
            log.warning(f"Praat error in harmonicity extraction: {e}")
        
        return {k: v if not np.isnan(v) else 0.0 for k, v in features.items()}

    def extract_formant_features(self, file_path):
        features = {f'f{i}': np.nan for i in range(1, 5)}
        try:
            snd = parselmouth.Sound(file_path)
            if snd.get_total_duration() < 0.03: 
                raise ValueError("Audio too short for formant extraction.")
            
            formant_obj = call(snd, "To Formant (burg)", 0.0025, 5, 5000, 0.025, 50)
            for i in range(1, 5):
                mean_freq = call(formant_obj, "Get mean", i, 0, 0, "Hertz")
                if np.isfinite(mean_freq):
                    features[f'f{i}'] = mean_freq
        except ValueError as e:
             raise FeatureExtractionError(f"Critical Praat error (Formants): {e}")
        except Exception as e:
            log.warning(f"Praat error in formant extraction: {e}")
            
        return {k: v if np.isfinite(v) else 0.0 for k, v in features.items()}

    def extract_pitch_features(self, y, sr):
        f0 = librosa.yin(y, fmin=self.f0min, fmax=self.f0max, sr=sr)
        f0 = f0[f0 > 0]
        
        if len(f0) > 1:
            # Perturbation of Pitch (PPE) based on log-frequency difference std dev
            PPE = np.std(np.diff(np.log(f0 + 1e-6))) 
        else:
            PPE = 0.0
            
        return {"PPE": PPE}

    def extract_intensity_features(self, y):
        rms = librosa.feature.rms(y=y)[0]
        if len(rms) == 0:
             return {"minIntensity": 0.0, "maxIntensity": 0.0, "meanIntensity": 0.0}
        return {
            "minIntensity": np.min(rms),
            "maxIntensity": np.max(rms),
            "meanIntensity": np.mean(rms)
        }

    def extract_mfcc_features(self, y, sr):
        n_mfcc = 7
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc+1)
        mfccs_to_use = mfccs[1:n_mfcc+1]
        log_energy = mfccs[0]
        
        delta_mfcc = librosa.feature.delta(mfccs_to_use, order=1)
        delta_delta_mfcc = librosa.feature.delta(mfccs_to_use, order=2)
        
        features = {
            "mean_Log_energy": np.mean(log_energy),
            "std_Log_energy": np.std(log_energy),
            "mean_delta_log_energy": np.mean(delta_mfcc[0]) if delta_mfcc.shape[1] > 0 else 0.0,
            "mean_delta_delta_log_energy": np.mean(delta_delta_mfcc[0]) if delta_delta_mfcc.shape[1] > 0 else 0.0
        }
        
        for i in range(n_mfcc):
            features[f"mean_MFCC_{i}th_coef"] = np.mean(mfccs_to_use[i]) if mfccs_to_use.shape[1] > 0 else 0.0
            features[f"std_MFCC_{i}th_coef"] = np.std(mfccs_to_use[i]) if mfccs_to_use.shape[1] > 0 else 0.0
        
        return features

    def extract_complexity_features(self, y):
        RPDE = 0.0
        DFA = 0.0
        try:
            # Recurrence Period Density Entropy (RPDE) - simplified/adapted from speech literature
            analytic_signal = hilbert(y)
            instantaneous_phase = np.unwrap(np.angle(analytic_signal))
            phase_diff = np.diff(instantaneous_phase)
            hist, _ = np.histogram(phase_diff, bins=50, density=True)
            hist = hist[hist > 0]
            RPDE = -np.sum(hist * np.log(hist + 1e-6))
            
            # Detrended Fluctuation Analysis (DFA)
            y_detrend = y - np.mean(y)
            y_cumsum = np.cumsum(y_detrend)
            n = len(y_cumsum)
            # Use log-spaced scales up to 1/4 of the signal length
            scale = np.logspace(1, np.log10(n / 4), 10).astype(int)
            F = []
            for s in scale:
                if s > n: continue
                rms = []
                for i in range(n // s):
                    seg = y_cumsum[i*s:(i+1)*s]
                    trend = np.polyfit(range(s), seg, 1)
                    detrended = seg - np.polyval(trend, range(s))
                    rms.append(np.sqrt(np.mean(detrended**2)))
                if rms: F.append(np.mean(rms))
            
            DFA = np.polyfit(np.log(scale[:len(F)]), np.log(F), 1)[0] if len(F) > 1 else 0.0
        except Exception as e: log.warning(f"Complexity feature extraction error: {e}")

        return {"RPDE": RPDE, "DFA": DFA}

    # Helper function for MFCC name fixing to match the model's feature list
    def _fix_mfcc_names(self, df):
        df_fixed = df.copy()
        for i in range(7):
            old_mean = f"mean_MFCC_{i}th_coef"
            old_std = f"std_MFCC_{i}th_coef"
            
            try:
                # Find the target name based on the known starting index in the feature list
                start_index_mean = self.columns.index('mean_MFCC_0th_coef')
                new_mean = self.columns[start_index_mean + i]
                df_fixed = df_fixed.rename(columns={old_mean: new_mean})
            except ValueError: pass
            
            try:
                start_index_std = self.columns.index('std_MFCC_0th_coef')
                new_std = self.columns[start_index_std + i]
                df_fixed = df_fixed.rename(columns={old_std: new_std})
            except ValueError: pass

        return df_fixed
        
    def extract_all_features(self, file_path, class_label=None):
        """
        Runs all extraction methods and returns a DataFrame prepared for model prediction.
        Raises FeatureExtractionError on critical failures (e.g., audio too short).
        """
        temp_file, y, sr = self._preprocess_audio(file_path)
        
        features = {}
        features['gender'] = class_label if class_label is not None else 0
        
        try:
            features.update(self.extract_pitch_features(y, sr))
            features.update(self.extract_jitter_shimmer(temp_file, y, sr))
            features.update(self.extract_harmonicity_features(temp_file))
            features.update(self.extract_formant_features(temp_file))
            features.update(self.extract_intensity_features(y))
            features.update(self.extract_mfcc_features(y, sr))
            features.update(self.extract_complexity_features(y))
            features.update(self.extract_tqwt_features(y))
        
        except FeatureExtractionError as e:
             # Critical error, propagate up immediately
             raise e
        except Exception as e:
             # Catch other unexpected extraction errors
             raise FeatureExtractionError(f"General error during feature extraction: {e}")

        # Cleanup Praat temp file
        if os.path.exists(temp_file):
            try: os.remove(temp_file)
            except OSError: pass 

        df = pd.DataFrame([features])
        
        # Apply the feature name fix
        df = self._fix_mfcc_names(df)
        
        # Reindex to ensure all columns are present and in the correct order, filling missing (soft-fail) features with 0
        df = df.reindex(columns=self.columns, fill_value=0)
        df = df.fillna(0.0) # Final check for any remaining NaNs
        
        return df