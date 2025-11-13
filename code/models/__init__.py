from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional, List, Dict, Any
import json
import sqlite3
import threading
import logging
from pathlib import Path

@dataclass
class ModelMetadata:
    """Model metadata representation"""
    version: int
    filename: str
    file_hash: str
    upload_date: str
    deployed_date: Optional[str]
    is_active: bool
    accuracy: float
    avg_inference_time: float
    total_inferences: int
    total_detections: int
    notes: str

@dataclass
class InferenceResult:
    """Inference result representation"""
    model_version: int
    image_name: str
    timestamp: str
    detections: List[Dict]
    inference_time: float
    confidence_scores: List[float]

@dataclass
class PerformanceMetrics:
    """Performance metrics for model evaluation"""
    model_version: int
    timestamp: str
    accuracy: float
    avg_confidence: float
    avg_inference_time: float
    detection_count: int

class Database:
    """Database handler for application data"""
    
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = None
        self.lock = threading.Lock()
        self._init_db()
    
    def get_connection(self):
        """Get a database connection"""
        if self.conn is None:
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
        return self.conn
    
    def _init_db(self):
        """Initialize database tables"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Create tables if they don't exist
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS models (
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
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS inferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version INTEGER NOT NULL,
                image_name TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                detections TEXT NOT NULL,
                inference_time REAL NOT NULL,
                confidence_scores TEXT NOT NULL,
                FOREIGN KEY (model_version) REFERENCES models (version)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                accuracy REAL,
                avg_confidence REAL,
                avg_inference_time REAL,
                detection_count INTEGER,
                FOREIGN KEY (model_version) REFERENCES models (version)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS deployment_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                reason TEXT,
                previous_version INTEGER,
                FOREIGN KEY (model_version) REFERENCES models (version)
            )
        ''')
        
        conn.commit()
        logging.info("Database initialized")
    
    # Add methods like register_model, activate_model, log_inference, etc. here
    # (Implementation details from the original code can be added here)

    def close(self):
        """Close the database connection"""
        if self.conn:
            self.conn.close()
            self.conn = None
