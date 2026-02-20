import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
KERAS_MODEL_DIR = os.path.join(OUTPUT_DIR, "model_keras")
TFLITE_MODEL_PATH = os.path.join(OUTPUT_DIR, "model_quant.tflite")
KERAS_MODEL_PATH = os.path.join(KERAS_MODEL_DIR, "best_model.keras")
C_HEADER_DIR = os.path.join(OUTPUT_DIR)
ARDUINO_DIR = os.path.join(BASE_DIR, "..", "arduino", "ecg_classifier")

# --- Signal Parameters ---
FS_ORIGINAL = 360       # MIT-BIH native sampling rate (Hz)
FS_TARGET = 250          # Arduino sampling rate (Hz)
BEAT_WINDOW = 128        # Samples per beat segment at FS_TARGET
BEAT_BEFORE_R = 50       # Samples before R-peak
BEAT_AFTER_R = 78        # Samples after R-peak (50+78=128)

# --- Filter Parameters ---
BANDPASS_LOW = 0.5       # Hz
BANDPASS_HIGH = 45.0     # Hz
BANDPASS_ORDER = 4
NOTCH_FREQ = 50.0        # Hz (mains frequency)
NOTCH_Q = 30.0

# --- AAMI Classification ---
NUM_CLASSES = 5
CLASS_NAMES = ["N", "S", "V", "F", "Q"]
CLASS_MAP = {
    # Normal
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    # Supraventricular ectopic
    "A": 1, "a": 1, "J": 1, "S": 1,
    # Ventricular ectopic
    "V": 2, "E": 2,
    # Fusion
    "F": 3,
    # Unknown / Paced
    "/": 4, "f": 4, "Q": 4,
}

# Non-beat annotation symbols to ignore
NON_BEAT_SYMBOLS = ["+", "~", "|", "!", "[", "]", "\"", "x", "(", ")", "p", "t", "u"]

# Pacemaker records to exclude (AAMI recommendation)
EXCLUDED_RECORDS = ["102", "104", "107", "217"]

# --- Inter-Patient Split (De Chazal et al.) ---
DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116",
    "118", "119", "122", "124", "201", "203", "205", "207",
    "208", "209", "215", "220", "223", "230",
]

DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123",
    "200", "202", "210", "212", "213", "214", "219", "221",
    "222", "228", "231", "232", "233", "234",
]

# --- Training Hyperparameters ---
EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.15
EARLY_STOPPING_PATIENCE = 10
LR_REDUCE_PATIENCE = 5
LR_REDUCE_FACTOR = 0.5

# --- Quantization ---
REPRESENTATIVE_DATASET_SIZE = 500

# Ensure output directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(KERAS_MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
