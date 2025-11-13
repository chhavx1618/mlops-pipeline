import cv2
import time
import logging
import threading
from pathlib import Path
from typing import List, Dict, Optional

from edge_impulse_linux.image import ImageImpulseRunner

from ..models import InferenceResult
from ..config import Config

class InferenceEngine:
    """Handles model loading and inference operations"""
    
    def __init__(self, db, registry):
        """
        Initialize the inference engine
        
        Args:
            db: Database instance
            registry: ModelRegistry instance
        """
        self.db = db
        self.registry = registry
        self.runner = None
        self.current_version = None
        self.model_info = None
        self.lock = threading.Lock()
        
        # Load the active model if available
        self.load_active_model()
    
    def load_active_model(self) -> bool:
        """
        Load the currently active model from the registry
        
        Returns:
            bool: True if model was loaded successfully
        """
        active = self.db.get_active_model()
        
        if not active:
            logging.warning("No active model found in database")
            return False
        
        model_path = self.registry.get_model_path(active.version)
        
        if not model_path.exists():
            logging.error(f"Active model v{active.version} not found at {model_path}")
            return False
        
        logging.info(f"Loading active model v{active.version} from {model_path}")
        return self.load_model(active.version, model_path)
    
    def load_model(self, version: int, model_path: Path) -> bool:
        """
        Load a specific model version
        
        Args:
            version: Model version to load
            model_path: Path to the model file
            
        Returns:
            bool: True if model was loaded successfully
        """
        with self.lock:
            try:
                # Clean up existing runner if any
                if self.runner:
                    try:
                        self.runner.stop()
                    except Exception as e:
                        logging.warning(f"Error stopping previous model: {e}")
                    self.runner = None
                    self.model_info = None
                
                logging.info(f"Loading model v{version} from {model_path}")
                
                # Verify file exists and is accessible
                if not model_path.exists():
                    logging.error(f"Model file does not exist: {model_path}")
                    return False
                
                # Initialize the runner
                self.runner = ImageImpulseRunner(str(model_path))
                self.model_info = self.runner.init()
                
                if not self.model_info:
                    logging.error("Model initialization failed")
                    self.runner = None
                    return False
                
                self.current_version = version
                logging.info(f"Model v{version} loaded successfully")
                return True
                
            except Exception as e:
                logging.error(f"Failed to load model v{version}: {e}")
                self.runner = None
                self.model_info = None
                self.current_version = None
                return False
    
    def predict(self, image_path: Path, confidence_threshold: float = Config.CONFIDENCE_THRESHOLD) -> InferenceResult:
        """
        Run inference on an image
        
        Args:
            image_path: Path to the input image
            confidence_threshold: Minimum confidence score for detections
            
        Returns:
            InferenceResult: Results of the inference
        """
        if not self.runner:
            raise RuntimeError("No model loaded")
        
        start_time = time.time()
        
        # Read and preprocess image
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        input_width = self.model_info['model_parameters']['image_input_width']
        input_height = self.model_info['model_parameters']['image_input_height']
        img_resized = cv2.resize(img, (input_width, input_height))
        
        # Run inference
        with self.lock:
            features, _ = self.runner.get_features_from_image(img_resized)
            res = self.runner.classify(features)
        
        inference_time = time.time() - start_time
        
        # Process results
        detections = []
        confidence_scores = []
        
        if 'bounding_boxes' in res['result']:
            for bb in res['result']['bounding_boxes']:
                if bb['value'] >= confidence_threshold:
                    detections.append({
                        'label': bb['label'],
                        'confidence': bb['value'],
                        'bbox': [bb['x'], bb['y'], bb['width'], bb['height']]
                    })
                    confidence_scores.append(bb['value'])
        
        # Create and return result
        result = InferenceResult(
            model_version=self.current_version,
            image_name=image_path.name,
            timestamp=datetime.now().isoformat(),
            detections=detections,
            inference_time=inference_time,
            confidence_scores=confidence_scores
        )
        
        return result
    
    def visualize_detections(self, image_path: Path, result: InferenceResult, output_path: Path):
        """
        Draw detection boxes on the image and save to output path
        
        Args:
            image_path: Path to the original image
            result: InferenceResult containing detections
            output_path: Path to save the output image
        """
        img = cv2.imread(str(image_path))
        
        for det in result.detections:
            x, y, w, h = det['bbox']
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 3)
            
            label = f"{det['label']} {det['confidence']:.2%}"
            cv2.putText(img, label, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imwrite(str(output_path), img)
    
    def __del__(self):
        """Clean up resources"""
        if self.runner:
            try:
                self.runner.stop()
            except:
                pass
