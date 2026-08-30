"""Argus: camera acquisition, tracking and alerting pipeline."""

from .detection import Detection, Detector, draw_detections
from .detection_logger import DetectionLogger
from .detection_pipeline import DetectionPipeline
from .face_detection import FaceDetector
from .face_embedding import FaceEmbedder
from .frame_acquisition import FrameAcquisition
from .object_detection import ObjectDetector
from .pipeline_stats import PerfLogger, PipelineStats
from .watchlist import FaceMatch, Watchlist

try:
    from .alerts import AlertManager, AlertRule
except ImportError:
    pass

try:
    from .behaviour import BehaviourAnalytics, CrossingLine
except ImportError:
    pass

try:
    from .camera_manager import CameraManager
except ImportError:
    pass

try:
    from .notifications import NotificationStore
except ImportError:
    pass

try:
    from .tracker import SORTTracker, Track
except ImportError:
    pass

try:
    from . import api as _api
except ImportError:
    pass

__all__ = [
    "AlertManager",
    "AlertRule",
    "BehaviourAnalytics",
    "CameraManager",
    "CrossingLine",
    "Detection",
    "DetectionLogger",
    "DetectionPipeline",
    "Detector",
    "FaceDetector",
    "FaceEmbedder",
    "FaceMatch",
    "FrameAcquisition",
    "NotificationStore",
    "ObjectDetector",
    "PerfLogger",
    "PipelineStats",
    "SORTTracker",
    "Track",
    "Watchlist",
    "draw_detections",
]
__version__ = "1.0.0"
