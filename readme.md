# MLOps PCB Detection System - Complete Documentation

## 📋 Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Installation](#installation)
4. [Configuration](#configuration)
5. [Core Components](#core-components)
6. [API Reference](#api-reference)
7. [Monitoring & Metrics](#monitoring--metrics)
8. [Deployment Workflows](#deployment-workflows)
9. [Troubleshooting](#troubleshooting)
10. [Best Practices](#best-practices)

---

## 🎯 Overview

The MLOps PCB Detection System is a production-grade, end-to-end machine learning operations platform designed specifically for PCB (Printed Circuit Board) defect detection on edge devices like Raspberry Pi 4.

### Key Features

- 🤖 **Edge Impulse Integration**: Native support for .eim model files
- 📦 **Model Registry**: Version-controlled model storage and management
- 🔄 **Auto-Deployment**: Watch folder for automatic model deployment
- 📊 **Real-time Monitoring**: Prometheus metrics and performance tracking
- 🎯 **Inference API**: RESTful API with sync operations
- 🗄️ **SQLite Database**: Persistent storage for models, inferences, and metrics
- 🔙 **Automatic Rollback**: Performance-based model rollback system
- 🌐 **Web Dashboard**: Beautiful UI for model management and inference
- 📈 **Drift Detection**: Automatic data drift monitoring
- 🚨 **Health Checks**: Built-in system health monitoring

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Web Dashboard (Flask)                    │
│  - Model Management  - Inference UI  - Metrics Viewer       │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────────┐
│                      REST API Layer                          │
│  /api/models  /api/predict  /metrics  /health               │
└────────┬─────────────┬──────────────┬────────────────┬──────┘
         │             │              │                │
    ┌────▼────┐  ┌────▼─────┐  ┌────▼────┐    ┌─────▼──────┐
    │ Model   │  │Inference │  │ Perf.   │    │ Deployment │
    │Registry │  │ Engine   │  │ Monitor │    │  Watcher   │
    └────┬────┘  └────┬─────┘  └────┬────┘    └─────┬──────┘
         │            │             │                │
         └────────────┴─────────────┴────────────────┘
                           │
                  ┌────────▼─────────┐
                  │  SQLite Database │
                  │  - Models        │
                  │  - Inferences    │
                  │  - Metrics       │
                  │  - Events        │
                  └──────────────────┘
```

### Data Flow

1. **Model Upload** → Model Registry → Database → Activation → Inference Engine
2. **Inference Request** → Inference Engine → Edge Impulse Runner → Results → Database
3. **Performance Monitoring** → Recent Inferences → Metrics Calculation → Rollback Decision
4. **Auto-Deployment** → File Watcher → Model Registration → Activation → Engine Reload

---

## 📥 Installation

### Prerequisites

```bash
# System Requirements
- Raspberry Pi 4 (4GB+ RAM recommended)
- Raspberry Pi OS (64-bit recommended)
- Python 3.8+
- 8GB+ storage space

# Required packages
sudo apt update
sudo apt install -y \
    python3-pip \
    python3-opencv \
    libatlas-base-dev \
    libportaudio2
```

### Python Dependencies

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install required packages
pip install flask
pip install opencv-python
pip install prometheus-client
pip install watchdog
pip install edge-impulse-linux
```

### Optional: Redis for Async Queue

```bash
# Install Redis (optional)
sudo apt install redis-server -y
pip install redis

# Start Redis
sudo systemctl start redis-server
sudo systemctl enable redis-server
```


## ⚙️ Configuration

### Config Class

All system configuration is centralized in the `Config` class:

```python
class Config:
    # Directory Structure
    BASE_DIR = Path("/opt/mlops-pcb")              # Root directory
    MODEL_REGISTRY_DIR = BASE_DIR / "models"       # Model storage
    DEPLOYMENT_WATCH_DIR = BASE_DIR / "deploy"     # Auto-deploy folder
    UPLOAD_DIR = BASE_DIR / "uploads"              # Image uploads
    OUTPUT_DIR = BASE_DIR / "output"               # Inference results
    DB_PATH = BASE_DIR / "mlops.db"                # SQLite database
    
    # Model Settings
    DEFAULT_MODEL = "model.eim"                    # Default model filename
    CONFIDENCE_THRESHOLD = 0.5                     # Min confidence for detections
    
    # Performance Thresholds
    DRIFT_DETECTION_WINDOW = 100                   # Number of inferences for drift
    ACCURACY_ROLLBACK_THRESHOLD = 0.7              # Min accuracy before rollback
    PERFORMANCE_DEGRADATION_THRESHOLD = 2.0        # Max inference time multiplier
    
    # Redis Configuration
    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
    REDIS_DB = int(os.getenv("REDIS_DB", "0"))
    
    # API Server
    API_HOST = "0.0.0.0"                          # Listen on all interfaces
    API_PORT = 8080                                # API server port
    METRICS_PORT = 9090                            # Prometheus metrics port
```

### Environment Variables

```bash
# Override Redis settings
export REDIS_HOST=localhost
export REDIS_PORT=6379
export REDIS_DB=0

# Run the system
python3 mlops_pcb_system.py
```

### Directory Structure

After initialization, the system creates:

```
/opt/mlops-pcb/
├── models/                    # Model registry
│   ├── model_v1.eim
│   ├── model_v2.eim
│   └── model_v3.eim
├── deploy/                    # Watch folder for auto-deployment
│   └── processed/             # Processed models moved here
├── uploads/                   # Uploaded images (temp storage)
├── output/                    # Inference results with visualizations
├── mlops.db                   # SQLite database
└── mlops.log                  # Application logs
```

---

## 🔧 Core Components

### 1. Database (`Database` class)

**Purpose**: Manages all persistent storage using SQLite

**Tables**:

```sql
-- Models table: Stores model metadata
CREATE TABLE models (
    version INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    file_hash TEXT UNIQUE NOT NULL,
    upload_date TEXT NOT NULL,
    deployed_date TEXT,
    is_active INTEGER DEFAULT 0,
    accuracy REAL DEFAULT 0.0,
    avg_inference_time REAL DEFAULT 0.0,
    total_inferences INTEGER DEFAULT 0,
    total_detections INTEGER DEFAULT 0,
    notes TEXT
);

-- Inferences table: Stores every inference result
CREATE TABLE inferences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version INTEGER NOT NULL,
    image_name TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    detections TEXT NOT NULL,           -- JSON array
    inference_time REAL NOT NULL,
    confidence_scores TEXT NOT NULL,    -- JSON array
    FOREIGN KEY (model_version) REFERENCES models (version)
);

-- Metrics table: Aggregated performance metrics
CREATE TABLE metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    accuracy REAL,
    avg_confidence REAL,
    avg_inference_time REAL,
    detection_count INTEGER,
    FOREIGN KEY (model_version) REFERENCES models (version)
);

-- Deployment events: Audit trail
CREATE TABLE deployment_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version INTEGER NOT NULL,
    event_type TEXT NOT NULL,           -- ACTIVATE, ROLLBACK, etc.
    timestamp TEXT NOT NULL,
    reason TEXT,
    previous_version INTEGER,
    FOREIGN KEY (model_version) REFERENCES models (version)
);
```

**Key Methods**:

```python
# Model management
db.register_model(filename, file_hash, notes)  # Register new model
db.activate_model(version)                      # Set active model
db.get_active_model()                           # Get currently active model
db.list_models()                                # List all models

# Inference tracking
db.log_inference(result)                        # Log inference result
db.get_recent_inferences(version, limit)        # Get recent inferences

# Performance monitoring
db.log_metrics(metrics)                         # Log performance metrics
db.log_deployment_event(version, type, reason)  # Log deployment events
```

**Thread Safety**: Uses `threading.Lock()` for safe concurrent access

---

### 2. Model Registry (`ModelRegistry` class)

**Purpose**: Manages model files and version control

**Features**:
- SHA256 hash-based deduplication
- Safe atomic file operations
- Version numbering
- File permission management

**Key Methods**:

```python
# Register a new model
version = registry.register_model(source_path, notes="Production model")
# Returns: version number (int)
# - Computes SHA256 hash
# - Checks for duplicates
# - Copies file to registry
# - Makes file executable
# - Registers in database

# Activate a model version
success = registry.activate_model(version)
# - Deactivates current model
# - Sets new model as active
# - Logs deployment event
# - Updates Prometheus metrics

# Get model file path
path = registry.get_model_path(version)
# Returns: Path to model_vN.eim file
```

**File Operations**:

```python
def safe_copy_file(source, dest):
    """
    Atomically copy file with proper permissions:
    1. Read source data
    2. Write to temporary file
    3. Set executable permissions (755)
    4. Atomic rename to destination
    """
```

---

### 3. Inference Engine (`InferenceEngine` class)

**Purpose**: Executes ML inference using Edge Impulse models

**Architecture**:
```
┌─────────────────────────────────────────┐
│         Inference Engine                │
├─────────────────────────────────────────┤
│ - runner: ImageImpulseRunner            │
│ - model_info: Dict (model metadata)     │
│ - current_version: int                  │
│ - lock: threading.Lock()                │
└─────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│      Edge Impulse Runner                │
│  - Load .eim model                      │
│  - Extract features from image          │
│  - Run inference                        │
│  - Return detections                    │
└─────────────────────────────────────────┘
```

**Key Methods**:

```python
# Load a model
engine.load_model(version, model_path)
# - Stops existing runner
# - Initializes ImageImpulseRunner
# - Validates model info
# - Sets permissions if needed

# Run inference
result = engine.predict(image_path, confidence_threshold=0.5)
# Returns: InferenceResult with:
#   - model_version
#   - image_name
#   - timestamp
#   - detections: [{'label', 'confidence', 'bbox'}]
#   - inference_time
#   - confidence_scores

# Visualize detections
engine.visualize_detections(image_path, result, output_path)
# - Draws bounding boxes
# - Adds labels with confidence
# - Saves annotated image
```

**Thread Safety**: Uses lock for concurrent inference requests

---

### 4. Performance Monitor (`PerformanceMonitor` class)

**Purpose**: Continuous monitoring and automatic rollback

**Monitoring Loop** (runs every 60 seconds):

```python
def _monitor_loop():
    while running:
        _check_performance()    # Accuracy monitoring
        _detect_drift()         # Data drift detection
        sleep(60)
```

### 5. Deployment Watcher (`DeploymentWatcher` class)

**Purpose**: Automatic model deployment via filesystem monitoring

**How It Works**:

```
1. Watch /opt/mlops-pcb/deploy/ directory
2. On new .eim file detected:
   ├─ Wait for file to be fully written
   ├─ Compute SHA256 hash
   ├─ Check for duplicates
   ├─ Register in model registry
   ├─ Activate new model
   ├─ Reload inference engine
   └─ Move to processed/ folder
```


### 6. Async Queue (`AsyncQueue` class)

**Purpose**: Redis-based asynchronous inference processing (optional)

**Note**: Currently disabled in UI but functional in backend

**Architecture**:

```
┌──────────────┐      ┌─────────────┐      ┌────────────────┐
│ API Request  │─────▶│ Redis Queue │─────▶│ Worker Thread  │
└──────────────┘      └─────────────┘      └────────────────┘
                            │                       │
                            │                       ▼
                            │              ┌─────────────────┐
                            │              │ Inference Engine│
                            │              └─────────────────┘
                            │                       │
                            │                       ▼
                            │              ┌─────────────────┐
                            └─────────────▶│ Save Results    │
                                           └─────────────────┘
```

**Key Methods**:

```python
# Enqueue a job
success = async_queue.enqueue(image_path, output_path)
# - Serializes job to JSON
# - Pushes to Redis list
# - Returns success status

# Worker processes jobs
def _worker_loop():
    while running:
        job = redis.blpop('inference_queue', timeout=1)
        if job:
            _process_job(job)
```

**Job Format**:

```json
{
    "image_path": "/opt/mlops-pcb/uploads/image.jpg",
    "output_path": "/opt/mlops-pcb/output/result_image.jpg",
    "timestamp": "2025-11-06T01:00:00.000000"
}
```

---

## 🌐 API Reference

### Base URL
```
http://localhost:8080
```

### Endpoints

#### 1. Dashboard

```http
GET /
```

Returns the web dashboard HTML interface.

---

#### 2. System Statistics

```http
GET /api/stats
```

**Response**:
```json
{
    "active_version": 1,
    "total_inferences": 150,
    "total_detections": 1250,
    "avg_confidence": 0.85,
    "queue_size": 0
}
```

---

#### 3. Health Check

```http
GET /health
```

**Response**:
```json
{
    "status": "healthy",
    "active_model": 1,
    "redis_available": true,
    "queue_size": 0,
    "timestamp": "2025-11-06T01:00:00.000000"
}
```

**Status Values**:
- `healthy`: System operational with active model
- `no_model`: No model loaded
- `degraded`: Model loaded but issues detected

---

#### 4. List Models

```http
GET /api/models
```

**Response**:
```json
[
    {
        "version": 2,
        "filename": "model.eim",
        "file_hash": "abc123...",
        "upload_date": "2025-11-06T00:00:00.000000",
        "deployed_date": "2025-11-06T00:05:00.000000",
        "is_active": true,
        "accuracy": 0.85,
        "avg_inference_time": 0.234,
        "total_inferences": 150,
        "total_detections": 1250,
        "notes": "Production model"
    },
    {
        "version": 1,
        "filename": "old_model.eim",
        "is_active": false,
        ...
    }
]
```

---

#### 5. Get Model Details

```http
GET /api/models/{version}
```

**Parameters**:
- `version` (path): Model version number

**Response**: Same as single model in list response

**Errors**:
- `404`: Model not found

---

#### 6. Upload Model

```http
POST /api/models/upload
```

**Content-Type**: `multipart/form-data`

**Parameters**:
- `model` (file): .eim model file (required)
- `notes` (string): Optional notes

**Response**:
```json
{
    "message": "Model v3 deployed",
    "version": 3
}
```

**Errors**:
- `400`: No file provided or invalid file type
- `500`: Deployment failed

---

#### 7. Activate Model

```http
POST /api/models/{version}/activate
```

**Parameters**:
- `version` (path): Model version to activate

**Response**:
```json
{
    "message": "Model v2 activated",
    "version": 2
}
```

**Errors**:
- `500`: Activation failed

---

#### 8. Delete Model

```http
DELETE /api/models/{version}
```

**Parameters**:
- `version` (path): Model version to delete

**Response**:
```json
{
    "message": "Model v1 deleted"
}
```

**Errors**:
- `400`: Cannot delete active model

---

#### 9. Run Inference

```http
POST /api/predict
```

**Content-Type**: `multipart/form-data`

**Parameters**:
- `image` (file): Image file (JPG, PNG, BMP)
- `async` (string): "true" for async processing (optional, requires Redis)

**Sync Response**:
```json
{
    "model_version": 2,
    "image_name": "pcb_board.jpg",
    "timestamp": "2025-11-06T01:00:00.000000",
    "detections": [
        {
            "label": "scratch",
            "confidence": 0.92,
            "bbox": [150, 200, 50, 30]
        },
        {
            "label": "missing_component",
            "confidence": 0.88,
            "bbox": [300, 150, 40, 40]
        }
    ],
    "inference_time": 0.234,
    "image_url": "/output/result_pcb_board.jpg",
    "async": false
}
```

**Async Response**:
```json
{
    "message": "Job queued for async processing",
    "async": true,
    "queue_size": 3
}
```

**Errors**:
- `400`: No image provided
- `500`: Inference failed

---

#### 10. Get Result Image

```http
GET /output/{filename}
```

**Parameters**:
- `filename` (path): Result image filename from inference response

Returns the image file with bounding boxes drawn.

---

#### 11. Prometheus Metrics

```http
GET /metrics
```

Returns Prometheus-formatted metrics (see Monitoring section).

---

## 📊 Monitoring & Metrics

### Prometheus Metrics

The system exports metrics in Prometheus format at `/metrics`.

#### Counters

```python
# Total inference requests
pcb_inferences_total{model_version="v2", status="success"} 150

# Total detections by type
pcb_detections_total{model_version="v2", label="scratch"} 45
pcb_detections_total{model_version="v2", label="missing_component"} 30

# Model deployments
pcb_model_deployments_total{status="success"} 5
pcb_model_deployments_total{status="failed"} 1

# Rollback events
pcb_model_rollbacks_total 2
```

#### Histograms

```python
# Inference latency distribution
pcb_inference_latency_seconds_bucket{model_version="v2", le="0.1"} 50
pcb_inference_latency_seconds_bucket{model_version="v2", le="0.5"} 140
pcb_inference_latency_seconds_bucket{model_version="v2", le="1.0"} 150
pcb_inference_latency_seconds_sum{model_version="v2"} 35.1
pcb_inference_latency_seconds_count{model_version="v2"} 150

# Confidence score distribution
pcb_confidence_score_bucket{model_version="v2", le="0.7"} 10
pcb_confidence_score_bucket{model_version="v2", le="0.9"} 120
pcb_confidence_score_bucket{model_version="v2", le="1.0"} 150
```

#### Gauges

```python
# Currently active model version
pcb_active_model_version 2

# Model accuracy (last N predictions)
pcb_model_accuracy{model_version="v2"} 0.85

# Data drift score
pcb_drift_score{model_version="v2"} 0.08

# Redis queue size
pcb_inference_queue_size 3
```

---

## 🚀 Deployment Workflows

### Method 1: Auto-Deployment (Recommended)

```bash
# Copy model to watch folder
cp new_model.eim /opt/mlops-pcb/deploy/

# System automatically deploys and activates
# Check logs for confirmation
tail -f /opt/mlops-pcb/mlops.log
```

**Output**:
```
📦 New model detected: new_model.eim
✓ Model registered: v3 (new_model.eim)
✓ Model v3 activated
✅ Model v3 loaded successfully: PCB Detection
✓ Model v3 deployment complete
```

---

### Method 2: Web UI Upload

1. Open dashboard: `http://localhost:8080`
2. Navigate to "🚀 Deploy" tab
3. Click upload area or drag & drop
4. Add notes (optional)
5. Click "🚀 Deploy"

---

### Method 3: API Upload

```bash
curl -X POST http://localhost:8080/api/models/upload \
  -F "model=@new_model.eim" \
  -F "notes=Production model v3"
```

---

### Method 4: Manual Registration

```python
from pathlib import Path
from mlops_system import Database, ModelRegistry

db = Database(Path("/opt/mlops-pcb/mlops.db"))
registry = ModelRegistry(db, Path("/opt/mlops-pcb/models"))

# Register model
version = registry.register_model(
    Path("path/to/model.eim"),
    notes="Manual deployment"
)

# Activate it
registry.activate_model(version)
```

---

## 🔍 Troubleshooting

### Common Issues

#### 1. Model Not Loading

**Symptom**:
```
❌ Failed to load model v1: Model file "..." is not executable
```

**Solution**:
```bash
# Fix permissions
chmod +x /opt/mlops-pcb/models/model_v1.eim

# Or let the system fix it automatically (restart)
```

---

#### 2. No Active Model

**Symptom**:
```
⚠️ No active model found in database
```

**Solution**:
```bash
# Deploy a model using any method above
# Or activate existing model via UI/API
```

---

#### 3. Redis Connection Failed

**Symptom**:
```
⚠️ Redis connection failed: Connection refused
Make sure Redis is running: sudo systemctl status redis-server
```

**Solution**:
```bash
# Install Redis
sudo apt install redis-server -y

# Start Redis
sudo systemctl start redis-server
sudo systemctl enable redis-server

# Restart the system
```

Note: System works without Redis, just without async queue.

---

#### 4. Inference Failed

**Symptom**:
```
❌ Model info not available
❌ Prediction error: Model not properly initialized
```

**Solution**:
```bash
# Check if model file exists
ls -la /opt/mlops-pcb/models/

# Check database for active model
sqlite3 /opt/mlops-pcb/mlops.db "SELECT * FROM models WHERE is_active=1;"

# Restart the system to reload
```

---

#### 5. Permission Denied

**Symptom**:
```
PermissionError: [Errno 13] Permission denied: '/opt/mlops-pcb/...'
```

**Solution**:
```bash
# Fix ownership
sudo chown -R $USER:$USER /opt/mlops-pcb/

# Or run with sudo
sudo -E venv/bin/python3 mlops_system.py
```

---

#### 6. Out of Memory

**Symptom**:
System crashes or becomes unresponsive during inference

**Solution**:
```bash
# Check memory usage
free -h

# Increase swap space
sudo dphys-swapfile swapoff
sudo nano /etc/dphys-swapfile
# Set CONF_SWAPSIZE=2048
sudo dphys-swapfile setup
sudo dphys-swapfile swapon

# Restart system
sudo reboot
```

---

### Diagnostic Commands

```bash
# Check system status
curl http://localhost:8080/health

# View recent logs
tail -100 /opt/mlops-pcb/mlops.log

# Check database
sqlite3 /opt/mlops-pcb/mlops.db
> SELECT * FROM models;
> SELECT * FROM inferences ORDER BY timestamp DESC LIMIT 10;
> SELECT * FROM deployment_events;
> .exit

# Check file permissions
ls -la /opt/mlops-pcb/models/

# Monitor system resources
htop

# Check port usage
sudo netstat -tulpn | grep 8080

# Test Edge Impulse
python3 -c "from edge_impulse_linux.image import ImageImpulseRunner; print('OK')"
```

---

## 🎯 Best Practices

### 1. Model Management

```bash
# Always test models before deployment
# Use descriptive version notes
# Keep at least 2 previous versions
# Monitor accuracy after deployment
# Set up rollback thresholds appropriately
```

### 2. Performance Optimization

```python
# Adjust confidence threshold based on use case
CONFIDENCE_THRESHOLD = 0.5  # Lower = more detections, more false positives

# Tune monitoring windows
DRIFT_DETECTION_WINDOW = 100  # Larger = more stable, slower detection

# Set realistic rollback thresholds
ACCURACY_ROLLBACK_THRESHOLD = 0.7  # Based on your model's baseline
```

### 3. Production Deployment

```bash
# Run as system service
sudo nano /etc/systemd/system/mlops-pcb.service

[Unit]
Description=MLOps PCB Detection System
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/pcb-detector
Environment="PATH=/home/pi/pcb-detector/venv/bin"
ExecStart=/home/pi/pcb-detector/venv/bin/python3 mlops_system.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target

# Enable and start
sudo systemctl daemon-reload
sudo systemctl enable mlops-pcb
sudo systemctl start mlops-pcb

# Check status
sudo systemctl status mlops-pcb
```

### 4. Backup Strategy

```bash
# Backup script
#!/bin/bash
BACKUP_DIR="/backup/mlops-pcb-$(date +%Y%m%d)"
mkdir -p $BACKUP_DIR

# Backup database
cp /opt/mlops-pcb/mlops.db $BACKUP_DIR/

# Backup active model
cp /opt/mlops-pcb/models/model_v*.eim $BACKUP_DIR/

# Backup logs
cp /opt/mlops-pcb/mlops.log $BACKUP_DIR/

echo "Backup complete: $BACKUP_DIR"

# Schedule with cron
# crontab -e
# 0 2 * * * /home/pi/backup-mlops.sh
```

### 5. Monitoring Setup

```bash
# Install Prometheus (optional)
wget https://github.com/prometheus/prometheus/releases/download/v2.45.0/prometheus-2.45.0.linux-arm64.tar.gz
tar xvfz prometheus-*.tar.gz
cd prometheus-*

# Configure prometheus.yml
cat > prometheus.yml << EOF
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'mlops-pcb'
    static_configs:
      - targets: ['localhost:8080']
    metrics_path: '/metrics'
EOF

# Start Prometheus
./prometheus --config.file=prometheus.yml

# Access at http://localhost:9090
```
## 📚 Additional Resources

### Documentation Links

- **Edge Impulse**: https://docs.edgeimpulse.com/
- **Flask**: https://flask.palletsprojects.com/
- **Prometheus**: https://prometheus.io/docs/
- **OpenCV**: https://docs.opencv.org/
- **SQLite**: https://www.sqlite.org/docs.html

### Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

### Changelog

#### v1.0.0 (2025-11-06)
- Initial release
- Model registry and version control
- Auto-deployment system
- Performance monitoring
- Prometheus metrics
- Web dashboard
- REST API
- SQLite database
- Automatic rollback

---

## 🎓 Glossary

**MLOps**: Machine Learning Operations - practices for deploying and maintaining ML systems in production

**Inference**: The process of using a trained model to make predictions on new data

**.eim file**: Edge Impulse Model file format

**Model Registry**: Centralized store for ML models with version control

**Drift Detection**: Monitoring for changes in data distribution over time

**Rollback**: Reverting to a previous model version

**Prometheus**: Open-source monitoring and alerting toolkit

**SQLite**: Lightweight embedded relational database

**Edge Device**: Computing device at the edge of a network (e.g., Raspberry Pi)

**Bounding Box**: Rectangle drawn around detected objects

**Confidence Score**: Model's certainty in its prediction (0-1)

**Throughput**: Number of inferences per second

**Latency**: Time taken to complete a single inference

