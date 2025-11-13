import json
import time
import logging
import threading
import redis
from pathlib import Path
from typing import Optional, Dict, Any

from ..config import Config
from prometheus_client import Gauge

class AsyncQueue:
    """Handles asynchronous processing of inference jobs using Redis"""
    
    def __init__(self, engine):
        """
        Initialize the async queue
        
        Args:
            engine: InferenceEngine instance
        """
        self.engine = engine
        self.redis_client = None
        self.enabled = False
        self.running = False
        self.worker_thread = None
        
        # Initialize metrics
        self.inference_queue_size = Gauge(
            'pcb_inference_queue_size', 
            'Number of jobs in the inference queue'
        )
        
        self._connect_redis()
    
    def _connect_redis(self):
        """Establish connection to Redis server"""
        try:
            logging.info(f"Connecting to Redis at {Config.REDIS_HOST}:{Config.REDIS_PORT}")
            self.redis_client = redis.Redis(
                host=Config.REDIS_HOST,
                port=Config.REDIS_PORT,
                db=Config.REDIS_DB,
                decode_responses=False,
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
                health_check_interval=30
            )
            
            # Test connection
            self.redis_client.ping()
            self.enabled = True
            logging.info("✓ Redis connected successfully")
            
        except redis.ConnectionError as e:
            logging.warning(f"Redis connection failed: {e}")
            self._handle_redis_error()
        except Exception as e:
            logging.warning(f"Redis error: {e}")
            self._handle_redis_error()
    
    def _handle_redis_error(self):
        """Handle Redis connection errors"""
        self.enabled = False
        self.redis_client = None
        logging.warning("Async processing disabled - Redis is required for this feature")
        logging.warning(f"Please ensure Redis is running: sudo systemctl start redis-server")
    
    def start_worker(self):
        """Start the background worker thread"""
        if not self.enabled:
            logging.warning("Cannot start worker: Redis not available")
            return
        
        if not self.engine.runner:
            logging.warning("No model loaded, attempting to load active model...")
            if not self.engine.load_active_model():
                logging.error("Cannot start async worker: No model available")
                return
        
        if self.running:
            return
            
        self.running = True
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
        logging.info("Async worker started")
    
    def stop_worker(self):
        """Stop the background worker thread"""
        self.running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=5)
            self.worker_thread = None
    
    def _worker_loop(self):
        """Main worker loop that processes jobs from the queue"""
        consecutive_errors = 0
        max_errors = 5
        
        logging.info("Worker started, waiting for jobs...")
        
        while self.running:
            try:
                # Check for new jobs with a 1-second timeout
                job_data = self.redis_client.blpop('inference_queue', timeout=1)
                
                if job_data:
                    _, job_json = job_data
                    job = json.loads(job_json)
                    logging.info(f"Processing job: {job.get('image_path', 'unknown')}")
                    
                    self._process_job(job)
                    consecutive_errors = 0  # Reset error counter on success
                    
                # Update queue size metric
                self._update_queue_metrics()
                
            except redis.ConnectionError as e:
                consecutive_errors += 1
                logging.error(f"Redis connection error (attempt {consecutive_errors}/{max_errors}): {e}")
                
                if consecutive_errors >= max_errors:
                    logging.error("Too many Redis errors, stopping worker")
                    self.enabled = False
                    break
                
                time.sleep(5)
                self._reconnect_redis()
                
            except json.JSONDecodeError as e:
                logging.error(f"Invalid job data: {e}")
                consecutive_errors = 0
                
            except Exception as e:
                logging.error(f"Worker error: {e}")
                consecutive_errors += 1
                time.sleep(1)
    
    def _process_job(self, job: Dict[str, Any]):
        """Process a single inference job"""
        try:
            image_path = Path(job['image_path'])
            output_path = Path(job['output_path'])
            
            if not image_path.exists():
                logging.error(f"Image not found: {image_path}")
                return
            
            # Ensure output directory exists
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Run inference
            result = self.engine.predict(image_path)
            self.engine.visualize_detections(image_path, result, output_path)
            
            logging.info(f"Job completed: {image_path.name} -> {output_path}")
            
        except Exception as e:
            logging.error(f"Job failed: {e}")
            raise
    
    def enqueue(self, image_path: Path, output_path: Path) -> bool:
        """
        Add a new job to the queue
        
        Args:
            image_path: Path to the input image
            output_path: Path to save the output image
            
        Returns:
            bool: True if job was enqueued successfully
        """
        if not self.enabled or not self.redis_client:
            logging.warning("Cannot enqueue: Redis not available")
            return False
        
        try:
            job = {
                'image_path': str(image_path.absolute()),
                'output_path': str(output_path.absolute()),
                'timestamp': time.time(),
                'attempts': 0
            }
            
            job_json = json.dumps(job)
            self.redis_client.rpush('inference_queue', job_json)
            
            self._update_queue_metrics()
            
            queue_size = self.redis_client.llen('inference_queue')
            logging.info(f"Job enqueued: {image_path.name} (queue size: {queue_size})")
            return True
            
        except redis.ConnectionError as e:
            logging.error(f"Redis connection error: {e}")
            self._handle_redis_error()
            return False
            
        except Exception as e:
            logging.error(f"Failed to enqueue job: {e}")
            return False
    
    def _update_queue_metrics(self):
        """Update queue size metric"""
        if not self.enabled or not self.redis_client:
            self.inference_queue_size.set(0)
            return
            
        try:
            queue_size = self.redis_client.llen('inference_queue')
            self.inference_queue_size.set(queue_size)
        except:
            self.inference_queue_size.set(0)
    
    def _reconnect_redis(self):
        """Attempt to reconnect to Redis"""
        try:
            if self.redis_client:
                try:
                    self.redis_client.ping()
                    self.enabled = True
                    logging.info("Redis reconnected successfully")
                    return
                except:
                    pass
            
            # Create new connection
            self._connect_redis()
            
        except Exception as e:
            logging.error(f"Failed to reconnect to Redis: {e}")
            self.enabled = False
    
    def get_queue_size(self) -> int:
        """
        Get current queue size
        
        Returns:
            int: Number of jobs in the queue, or 0 if queue is not available
        """
        if not self.enabled or not self.redis_client:
            return 0
            
        try:
            return self.redis_client.llen('inference_queue')
        except:
            return 0
