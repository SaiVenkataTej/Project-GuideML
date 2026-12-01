import os
import tempfile

# Windows Fix: Set joblib temp folder to a stable local path to avoid FileNotFoundError and deadlocks during multiprocessing in tests
JOBLIB_TEMP = os.path.join(tempfile.gettempdir(), 'joblib_tests')
os.makedirs(JOBLIB_TEMP, exist_ok=True)
os.environ['JOBLIB_TEMP_FOLDER'] = JOBLIB_TEMP

# Isolate test runs from the user's local instance/guideml.db unless explicitly overridden
TEST_DB_PATH = os.path.join(tempfile.gettempdir(), 'guideml_pytest.db').replace('\\', '/')
os.environ.setdefault('GUIDEML_DATABASE_URL', f'sqlite:///{TEST_DB_PATH}')
os.environ.setdefault('MLFLOW_TRACKING_URI', f"sqlite:///{os.path.join(tempfile.gettempdir(), 'guideml_pytest_mlflow.db').replace(chr(92), '/')}")
