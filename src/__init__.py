"""DeepGate-FaceRec: Face Recognition via Deep Metric & Embedding Learning."""

from src import data, losses, metrics, mining, models, trainer
from src.data import (
    PKBatchSampler,
    build_identity_index_map,
    get_eval_transforms,
    get_train_transforms,
)
from src.dummy_functions import dummy_function
from src.losses import TripletMarginLoss
from src.mining import mine_semi_hard_triplets
from src.models import FaceEmbeddingNet
from src.trainer import extract_embeddings, train, train_one_epoch, validate

__version__ = "0.1.0"

__all__ = [
    "FaceEmbeddingNet",
    "PKBatchSampler",
    "TripletMarginLoss",
    "__version__",
    "build_identity_index_map",
    "data",
    "dummy_function",
    "extract_embeddings",
    "get_eval_transforms",
    "get_train_transforms",
    "losses",
    "metrics",
    "mine_semi_hard_triplets",
    "mining",
    "models",
    "train",
    "train_one_epoch",
    "trainer",
    "validate",
]
