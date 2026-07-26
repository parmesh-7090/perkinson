# app.py

import os
import sys

def configure_ffmpeg_path():
    """
    Adds the bundled 'bin' directory to the system's PATH.
    This ensures that libraries like pydub can find ffmpeg and ffprobe.
    """
    # Get the base directory of the application
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # Construct the path to the 'bin' directory
    bin_path = os.path.join(base_dir, "bin")

    # Check if the executables exist to avoid adding an invalid path
    ffmpeg_exe = os.path.join(bin_path, "ffmpeg.exe")
    ffprobe_exe = os.path.join(bin_path, "ffprobe.exe")

    if os.path.exists(ffmpeg_exe) and os.path.exists(ffprobe_exe):
        print("INFO: Found ffmpeg and ffprobe. Adding bin directory to system PATH.")
        # Prepend the bin path to the system's PATH environment variable
        os.environ["PATH"] = bin_path + os.pathsep + os.environ.get("PATH", "")
    else:
        print("CRITICAL WARNING: Could not find ffmpeg.exe and/or ffprobe.exe in the 'bin' directory.")
        print("Audio conversion will likely fail.")

# Run the configuration at the very start
configure_ffmpeg_path()

import shutil
import tempfile
import sys # Still needed for sys.exit in main block

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

# --- Specific Imports from Local Modules (Classes) ---
from config import AppConfig 
from errors import ConfigurationError, ModelLoadError, AudioProcessingError, FeatureExtractionError
from utils import AppUtils
from features import AudioFeatureExtractor
from models import ModelManager
# EDA utility imports (assuming they exist)
from eda_utils import (
    generate_eda_page_content,
    run_model_training_simulation,
    generate_univariate_plot,
    generate_bivariate_plot,
    data as eda_data_df 
)

# =============================================================================
# 0. APPLICATION BOOTSTRAPPING
# =============================================================================

# 0.1 FFMPEG CONFIGURATION (Must run first)
try:
    AppUtils.configure_ffmpeg_path() 
except ConfigurationError as e:
    print(f"FATAL CONFIGURATION ERROR: {e}")
    # Allow the app to start, but prediction will fail later if used
    pass 

# 0.2 Configure Logging
log = AppUtils.setup_logging()

# 0.3 Load Models/Scaler (Initialize ModelManager)
model_manager = None
try:
    model_manager = ModelManager()
except ModelLoadError:
    log.critical("Application initialized without models. Prediction functionality is disabled.")

# 0.4 Initialize Feature Extractor
extractor = AudioFeatureExtractor()

# 0.5 Load Sample Audio Data
DEFAULT_AUDIOS = AppUtils.load_samples_from_directory(log)

# 0.6 Initialize Flask App (using AppConfig properties)
app = Flask(__name__, 
            static_folder=AppConfig.STATIC_FOLDER, 
            template_folder=os.path.join(AppConfig.BASE_DIR, 'templates'))
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024


# =============================================================================
# 1. FLASK ROUTES
# =============================================================================

@app.route('/')
def index():
    return render_template('index.html', default_audios=DEFAULT_AUDIOS)

@app.route('/predict', methods=['POST'])
def predict():
    # Model check via ModelManager
    if not (model_manager and model_manager.is_loaded()):
        return jsonify({'error': 'Models not loaded. Check server logs.'}), 500

    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided.'}), 400

    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    gender_str = request.form.get('gender', 'male').lower()
    gender_numeric = 0 if gender_str == 'male' else 1

    temp_dir = tempfile.mkdtemp()
    try:
        original_path = os.path.join(temp_dir, secure_filename(file.filename or 'upload'))
        file.save(original_path)
        
        # 1. Convert to WAV (using AppUtils)
        wav_path = os.path.join(temp_dir, 'processed.wav')
        AppUtils.convert_to_wav(original_path, wav_path, log) # Raises AudioProcessingError

        # 2. Extract Features
        df_features = extractor.extract_all_features(wav_path, class_label=gender_numeric) # Raises FeatureExtractionError
        
        if df_features.empty:
            return jsonify({'error': 'Could not extract features from the audio.'}), 500

        # 3. Ensemble Prediction (using ModelManager)
        prediction_result = model_manager.ensemble_predict(df_features)
        
        log.info(f"Prediction successful. Result: {prediction_result['prediction_label']}")

        return jsonify({
            'prediction_label': prediction_result['prediction_label'],
            'risk_score': prediction_result['risk_score'],
            'details': prediction_result['details'],
            'status_code': prediction_result['final_prediction_status']
        })

    except AudioProcessingError as e:
        log.error(f"Prediction failed due to audio processing: {e}")
        return jsonify({'error': f'Failed to process audio file format: {e}'}), 500
    
    except FeatureExtractionError as e:
        log.error(f"Prediction failed due to feature extraction: {e}")
        return jsonify({'error': f'Could not extract features from the audio. Audio might be too short or low quality: {e}'}), 500

    except Exception as e:
        log.error(f"An unexpected error occurred in /predict: {e}", exc_info=True)
        return jsonify({'error': 'An internal server error occurred.'}), 500
    
    finally:
        shutil.rmtree(temp_dir)


@app.route('/audio/<path:filename>')
def serve_audio(filename):
    return send_from_directory(AppConfig.AUDIO_FOLDER, filename)

@app.route('/about')
def about():
    return render_template('about.html', default_audios=DEFAULT_AUDIOS)

# --- EDA Routes ---

@app.route('/eda')
def eda():
    content = generate_eda_page_content()
    return render_template('eda.html', default_audios=DEFAULT_AUDIOS, content=content)

@app.route('/eda_data')
def eda_data_route():
    """Handles all dynamic data requests from the /eda page."""
    request_type = request.args.get('type')
    # ... (rest of the eda_data_route logic remains the same, using eda_data_df)
    
    if eda_data_df.empty:
        return jsonify({'dynamic_plot': '<p class="text-red-500">Error: Data not loaded. Check eda_utils.py log.</p>'}), 500
        
    if request_type == 'univariate':
        feature = request.args.get('feature')
        if feature:
            html_plot = generate_univariate_plot(eda_data_df, feature)
            return jsonify({'dynamic_plot': html_plot})
        return jsonify({'dynamic_plot': '<p class="text-red-500">Error: Invalid feature selected.</p>'})

    elif request_type == 'bivariate':
        feature1 = request.args.get('feature1')
        feature2 = request.args.get('feature2')
        if feature1 and feature2:
            html_plot = generate_bivariate_plot(eda_data_df, feature1, feature2)
            return jsonify({'dynamic_plot': html_plot})
        return jsonify({'dynamic_plot': '<p class="text-red-500">Error: Invalid features selected.</p>'})

    elif request_type == 'train_sim':
        try:
            model = request.args.get('model', 'RandomForest')
            n_estimators = request.args.get('n_estimators', 200)
            max_depth = request.args.get('max_depth', 10)
            learning_rate = request.args.get('learning_rate', 0.1)
            C = request.args.get('C', 1.0)
            gamma = request.args.get('gamma', 0.1)
            
            training_html = run_model_training_simulation(
                model, n_estimators, max_depth, learning_rate, C, gamma
            )
            return jsonify({'training_process': training_html})
        except Exception as e:
            log.error(f"Error in training simulation: {e}", exc_info=True)
            return jsonify({'training_process': f'<p class="text-red-500">Training Error: {e}</p>'})

    return jsonify({'error': 'Invalid request type for /eda_data'}), 400


# =============================================================================
# 2. APPLICATION RUNNER
# =============================================================================

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)