import os
import sys
import uuid
import markdown

# Windows Fix: Set joblib temp folder to a stable local path to avoid FileNotFoundError during multiprocessing
JOBLIB_TEMP = os.path.abspath(os.path.join(os.path.dirname(__file__), 'tmp', 'joblib'))
os.makedirs(JOBLIB_TEMP, exist_ok=True)
os.environ['JOBLIB_TEMP_FOLDER'] = JOBLIB_TEMP

from flask import Flask, flash, jsonify, redirect, render_template, request, send_from_directory, session, url_for

# Add core_recommender package to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core_recommender.config import ExperimentConfig
from core_recommender.exceptions import ConfigurationError
from core_recommender.knowledge_base import MODEL_KNOWLEDGE

try:
    from interface.job_manager import job_manager
except ImportError:
    from job_manager import job_manager

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'supersecretkey_dev_only')  # Set SECRET_KEY env var in production

app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
app.config['IMAGE_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'images')
app.config['MODEL_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'models')
app.config['JOBS_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'jobs')

# Ensure required directories exist at runtime
for folder in [
    app.config['UPLOAD_FOLDER'],
    app.config['IMAGE_FOLDER'],
    app.config['MODEL_FOLDER'],
    app.config['JOBS_FOLDER'],
]:
    os.makedirs(folder, exist_ok=True)

# Maximum allowed CSV upload size (50 MB)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _error_response(message: str, status_code: int = 400):
    if request.headers.get('Accept') == 'application/json' or request.is_json:
        return jsonify({'error': message}), status_code
    flash(message, 'danger')
    return redirect('/')


def _parse_optional_int(raw: str, default: int, field_name: str) -> int:
    if raw is None or raw.strip() == '':
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"{field_name} must be an integer, got {raw!r}.") from exc


def _parse_optional_float(raw: str, default: float, field_name: str) -> float:
    if raw is None or raw.strip() == '':
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"{field_name} must be a decimal number, got {raw!r}.") from exc


# --- Routes ---

@app.route('/')
def home():
    """Renders the main upload page with recent experiment history."""
    recent_jobs = job_manager.list_jobs(limit=8)
    return render_template('index.html', recent_jobs=recent_jobs)


@app.route('/process', methods=['POST'])
def process():
    """Validates uploaded CSV + experiment config and queues a background AutoML job."""
    if 'file' not in request.files:
        return _error_response('No file part in the request', 400)

    file = request.files['file']
    if file.filename == '':
        return _error_response('No file selected', 400)

    if not file.filename.lower().endswith('.csv'):
        return _error_response('Only CSV files are allowed', 400)

    # File size guard — reject uploads over 50 MB before saving to disk.
    file.seek(0, 2)
    file_size = file.tell()
    file.seek(0)
    if file_size > MAX_UPLOAD_BYTES:
        msg = f'Error: File too large ({file_size // (1024*1024)} MB). Maximum allowed size is 50 MB.'
        return _error_response(msg, 400)

    target_column = request.form.get('target_column', '').strip()
    if not target_column:
        return _error_response('Target column is required', 400)

    selected_models = request.form.getlist('models')
    if selected_models:
        flattened = []
        for model in selected_models:
            if ',' in model:
                flattened.extend([m.strip() for m in model.split(',') if m.strip()])
            elif model.strip():
                flattened.append(model.strip())
        selected_models = flattened
    else:
        return _error_response('Please select at least one model to train.', 400)

    try:
        task_type = (request.form.get('task_type') or 'auto').strip().lower()
        random_state = _parse_optional_int(request.form.get('random_state'), 42, 'random_state')
        cv_folds = _parse_optional_int(request.form.get('cv_folds'), 3, 'cv_folds')
        n_trials = _parse_optional_int(request.form.get('n_trials'), 10, 'n_trials')
        n_jobs = _parse_optional_int(request.form.get('n_jobs'), 1, 'n_jobs')
        test_size = _parse_optional_float(request.form.get('test_size'), 0.2, 'test_size')
        enable_mlflow_raw = request.form.get('enable_mlflow', 'true').strip().lower()
        enable_mlflow = enable_mlflow_raw not in ('0', 'false', 'no', 'off')

        exp_config = ExperimentConfig(
            target_column=target_column,
            task_type=task_type,
            selected_models=selected_models,
            test_size=test_size,
            random_state=random_state,
            cv_folds=cv_folds,
            n_trials=n_trials,
            n_jobs=n_jobs,
            enable_mlflow=enable_mlflow,
        )
    except ConfigurationError as exc:
        return _error_response(str(exc), 400)

    upload_filename = f"dataset_{uuid.uuid4().hex[:10]}.csv"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], upload_filename)
    file.save(filepath)

    job_id = job_manager.start_job(
        filepath=filepath,
        target_column=exp_config.target_column,
        selected_models=exp_config.selected_models,
        image_folder=app.config['IMAGE_FOLDER'],
        model_folder=app.config['MODEL_FOLDER'],
        experiment_config=exp_config,
        dataset_filename=file.filename,
        job_root_dir=app.config['JOBS_FOLDER'],
    )

    session['result_id'] = job_id

    return jsonify({
        'job_id': job_id,
        'status': 'started',
        'config_hash': exp_config.config_hash(),
        'message': 'Pipeline queued for execution in background worker pool.',
    }), 202


@app.route('/job_status/<job_id>')
def job_status(job_id: str):
    """Poll endpoint to check background AutoML progress and status."""
    job = job_manager.get_job(job_id)
    if not job:
        return jsonify({'status': 'not_found', 'error': 'Job not found'}), 404

    if job['status'] == 'completed':
        session['result_id'] = job['id']

    return jsonify({
        'job_id': job['id'],
        'status': job['status'],
        'progress': job.get('progress', 0),
        'step': job.get('current_step', ''),
        'error': job.get('error'),
        'config_hash': job.get('config_hash'),
        'mlflow_run_id': job.get('mlflow_run_id'),
    })


@app.route('/jobs/<job_id>/cancel', methods=['POST'])
def cancel_job(job_id: str):
    """Request cooperative cancellation of a queued or running job."""
    ok, state = job_manager.cancel_job(job_id)
    if state == 'not_found':
        return jsonify({'error': 'Job not found'}), 404
    if not ok:
        return jsonify({'job_id': job_id, 'status': state, 'message': f'Job is already {state}.'}), 409
    return jsonify({'job_id': job_id, 'status': state}), 200


@app.route('/jobs/<job_id>/artifacts/<path:filename>')
def job_artifact(job_id: str, filename: str):
    """Serve isolated per-job visual or config artifacts safely."""
    job = job_manager.get_job(job_id)
    if not job or not job.get('artifact_dir'):
        return jsonify({'error': 'Artifact not found'}), 404

    artifact_dir = job['artifact_dir']
    image_dir = os.path.join(artifact_dir, 'images')
    if os.path.isfile(os.path.join(image_dir, filename)):
        return send_from_directory(image_dir, filename)
    if os.path.isfile(os.path.join(artifact_dir, filename)):
        return send_from_directory(artifact_dir, filename)
    return jsonify({'error': 'Artifact not found'}), 404


@app.route('/api/experiments')
def api_experiments():
    """Return persisted experiment history from SQL."""
    limit = min(100, max(1, request.args.get('limit', default=25, type=int)))
    status = request.args.get('status')
    jobs = job_manager.list_jobs(limit=limit, status=status)
    payload = [
        {
            'job_id': j['job_id'],
            'status': j['status'],
            'dataset_filename': j.get('dataset_filename'),
            'target_column': j.get('target_column'),
            'task_type': j.get('task_type'),
            'best_model_name': j.get('best_model_name'),
            'primary_metric_name': j.get('primary_metric_name'),
            'primary_metric_value': j.get('primary_metric_value'),
            'config_hash': j.get('config_hash'),
            'mlflow_run_id': j.get('mlflow_run_id'),
            'created_at': j.get('created_at'),
            'completed_at': j.get('completed_at'),
        }
        for j in jobs
    ]
    return jsonify({'experiments': payload})


@app.route('/api/experiments/<job_id>')
def api_experiment_detail(job_id: str):
    """Return persisted metadata, config, and model runs for a single experiment."""
    job = job_manager.get_job(job_id)
    if not job:
        return jsonify({'error': 'Experiment not found'}), 404
    return jsonify({
        'job_id': job['job_id'],
        'status': job['status'],
        'dataset_filename': job.get('dataset_filename'),
        'dataset_sha256': job.get('dataset_sha256'),
        'target_column': job.get('target_column'),
        'task_type': job.get('task_type'),
        'config': job.get('config'),
        'config_hash': job.get('config_hash'),
        'best_model_name': job.get('best_model_name'),
        'primary_metric_name': job.get('primary_metric_name'),
        'primary_metric_value': job.get('primary_metric_value'),
        'mlflow_experiment_id': job.get('mlflow_experiment_id'),
        'mlflow_run_id': job.get('mlflow_run_id'),
        'model_runs': job.get('model_runs', []),
        'created_at': job.get('created_at'),
        'completed_at': job.get('completed_at'),
    })


@app.route('/dashboard')
def dashboard():
    """Displays the results dashboard for a specific or most recent completed job."""
    job_id = request.args.get('job_id') or session.get('result_id')
    if not job_id:
        recent_completed = job_manager.list_jobs(limit=1, status='completed')
        if recent_completed:
            job_id = recent_completed[0]['job_id']

    if not job_id:
        flash('No analysis results found. Please submit a dataset first.', 'info')
        return redirect('/')

    job = job_manager.get_job(job_id)
    results = job.get('results') if job and job.get('status') == 'completed' else None

    if not results:
        flash('Results not ready or job expired. Please try again.', 'warning')
        return redirect('/')

    session['result_id'] = job_id
    task_type = results['task_type']
    primary_metric_key = 'F1 Score' if task_type == 'classification' else 'RMSE'
    best_score = results['best_model']['metrics'].get(primary_metric_key, 0.0)
    best_model_name = results['best_model']['name']

    kb_key = best_model_name
    for key in MODEL_KNOWLEDGE.keys():
        if key.lower() in best_model_name.lower():
            kb_key = key
            break

    knowledge = MODEL_KNOWLEDGE.get(kb_key, {})

    artifact_dir = job.get('artifact_dir')
    img_folder = os.path.join(artifact_dir, 'images') if artifact_dir else app.config['IMAGE_FOLDER']

    def _artifact_url(filename: str):
        if os.path.exists(os.path.join(img_folder, filename)):
            return url_for('job_artifact', job_id=job_id, filename=filename)
        return None

    formatted_results = {
        'job_id': job_id,
        'summary': {
            'best_model': best_model_name,
            'primary_metric': primary_metric_key,
            'score': best_score,
            'task': task_type.upper(),
            'description': {
                'story': knowledge.get('story', 'Model trained successfully.'),
                'best_for': knowledge.get('best_for', 'General analysis')
            }
        },
        'metadata': {
            'config_hash': job.get('config_hash') or results.get('config_hash'),
            'dataset_sha256': job.get('dataset_sha256') or (results.get('dataset_fingerprint') or {}).get('sha256'),
            'dataset_filename': job.get('dataset_filename'),
            'mlflow_run_id': job.get('mlflow_run_id'),
            'mlflow_experiment_id': job.get('mlflow_experiment_id'),
            'config': job.get('config') or results.get('config') or {},
        },
        'leaderboard': results.get('leaderboard', []),
        'images': {
            'heatmap': _artifact_url('heatmap.png'),
            'histograms': _artifact_url('histograms.png'),
            'diagnostics_1': (
                _artifact_url('roc_curve.png')
                if task_type == 'classification'
                else _artifact_url('residuals.png')
            ),
            'diagnostics_2': (
                _artifact_url('confusion_matrix.png')
                if task_type == 'classification'
                else _artifact_url('predicted_vs_actual.png')
            ),
            'importance': _artifact_url('feature_importance.png') or _artifact_url('coefficients.png'),
            'shap': _artifact_url('shap_summary.png'),
        },
        'explainability': {
            'parameters': results['best_model'].get('explainability', {}).get('parameters', {})
        },
        'best_model': {
            'pipeline_log': results['best_model'].get('pipeline_log', [])
        }
    }

    return render_template('dashboard.html', results=formatted_results)


@app.route('/download_model')
def download_model():
    """Downloads the trained model artifact for the requested or active job."""
    job_id = request.args.get('job_id') or session.get('result_id')
    if job_id:
        job = job_manager.get_job(job_id)
        model_path = job.get('model_path') if job else None
        if model_path and os.path.exists(model_path):
            return send_from_directory(
                os.path.dirname(model_path),
                os.path.basename(model_path),
                as_attachment=True,
                download_name=f"best_model_{job_id[:8]}.pkl",
            )

    legacy_path = os.path.join(app.config['MODEL_FOLDER'], 'best_model.pkl')
    if os.path.exists(legacy_path):
        return send_from_directory(app.config['MODEL_FOLDER'], 'best_model.pkl', as_attachment=True)
    return jsonify({'error': 'Model not found'}), 404


@app.route('/docs')
def docs():
    """Renders the docs.md file as an HTML page."""
    docs_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'docs', 'docs.md'))
    with open(docs_path, 'r', encoding='utf-8') as f:
        content = f.read()
    html_content = markdown.markdown(content, extensions=['fenced_code', 'tables'])
    return render_template('docs.html', content=html_content)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV', 'production') != 'production'
    app.run(debug=debug, host='0.0.0.0', port=port)
