import time
import logging
import threading
from datetime import datetime
from typing import List, Optional

from prometheus_client import Gauge, Counter

from ..models import PerformanceMetrics, InferenceResult
from ..config import Config

class PerformanceMonitor:
    """Monitors model performance and detects data drift"""
    
    def __init__(self, db, engine, registry):
        """
        Initialize the performance monitor
        
        Args:
            db: Database instance
            engine: InferenceEngine instance
            registry: ModelRegistry instance
        """
        self.db = db
        self.engine = engine
        self.registry = registry
        self.running = False
        self.thread = None
        
        # Initialize metrics
        self.model_accuracy = Gauge(
            'pcb_model_accuracy', 
            'Model accuracy (last N predictions)', 
            ['model_version']
        )
        
        self.drift_score = Gauge(
            'pcb_drift_score', 
            'Data drift score', 
            ['model_version']
        )
        
        self.rollback_counter = Counter(
            'pcb_model_rollbacks_total', 
            'Model rollback events'
        )
    
    def start(self):
        """Start the monitoring thread"""
        if self.running:
            return
            
        self.running = True
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
        logging.info("Performance monitor started")
    
    def stop(self):
        """Stop the monitoring thread"""
        self.running = False
        if self.thread:
            self.thread.join()
            self.thread = None
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.running:
            try:
                self._check_performance()
                self._detect_drift()
                time.sleep(60)  # Check every minute
            except Exception as e:
                logging.error(f"Monitor error: {e}")
                time.sleep(5)  # Wait before retrying on error
    
    def _check_performance(self):
        """Check model performance and trigger rollback if needed"""
        if not self.engine.current_version:
            return
        
        recent = self.db.get_recent_inferences(
            self.engine.current_version, 
            Config.DRIFT_DETECTION_WINDOW
        )
        
        if len(recent) < 10:  # Need at least 10 samples for meaningful metrics
            return
        
        # Calculate metrics
        total_detections = sum(len(r.detections) for r in recent)
        avg_inference_time = sum(r.inference_time for r in recent) / len(recent)
        
        all_confidences = []
        for r in recent:
            all_confidences.extend(r.confidence_scores)
        
        avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
        
        # Log metrics
        metrics = PerformanceMetrics(
            model_version=self.engine.current_version,
            timestamp=datetime.now().isoformat(),
            accuracy=avg_confidence,  # Using avg confidence as a proxy for accuracy
            avg_confidence=avg_confidence,
            avg_inference_time=avg_inference_time,
            detection_count=total_detections
        )
        
        self.db.log_metrics(metrics)
        
        # Update Prometheus metrics
        self.model_accuracy.labels(
            model_version=f"v{self.engine.current_version}"
        ).set(avg_confidence)
        
        # Check for accuracy degradation
        if avg_confidence < Config.ACCURACY_ROLLBACK_THRESHOLD:
            logging.warning(f"Model accuracy dropped to {avg_confidence:.2%}")
            self._trigger_rollback("Low accuracy")
    
    def _detect_drift(self):
        """Detect data drift in model predictions"""
        if not self.engine.current_version:
            return
        
        recent = self.db.get_recent_inferences(
            self.engine.current_version, 
            Config.DRIFT_DETECTION_WINDOW
        )
        
        if len(recent) < 50:  # Need sufficient samples for drift detection
            return
        
        # Calculate confidence variance as a simple drift indicator
        all_confidences = []
        for r in recent:
            all_confidences.extend(r.confidence_scores)
        
        if not all_confidences:
            return
        
        # Simple drift detection using variance of confidence scores
        mean_conf = sum(all_confidences) / len(all_confidences)
        variance = sum((x - mean_conf) ** 2 for x in all_confidences) / len(all_confidences)
        
        # Update drift score metric
        self.drift_score.labels(
            model_version=f"v{self.engine.current_version}"
        ).set(variance)
        
        # Log drift if detected
        if variance > 0.15:  # Threshold for drift detection
            logging.warning(f"Data drift detected: variance={variance:.3f}")
    
    def _trigger_rollback(self, reason: str):
        """
        Trigger rollback to previous model version
        
        Args:
            reason: Reason for the rollback
        """
        current_version = self.engine.current_version
        
        if not current_version:
            logging.error("Cannot rollback: no active model")
            return
        
        # Find previous deployed model
        models = self.db.list_models()
        previous = None
        
        for model in models:
            if model.version < current_version and model.deployed_date:
                previous = model
                break
        
        if not previous:
            logging.error("No previous model to rollback to")
            return
        
        logging.warning(f"Rolling back from v{current_version} to v{previous.version}")
        
        # Activate previous model
        if self.registry.activate_model(previous.version):
            self.engine.load_active_model()
            self.rollback_counter.inc()
            
            # Log the rollback event
            self.db.log_deployment_event(
                previous.version,
                "ROLLBACK",
                reason,
                current_version
            )
            
            logging.info(f"Successfully rolled back to v{previous.version}")
        else:
            logging.error(f"Failed to rollback to v{previous.version}")
