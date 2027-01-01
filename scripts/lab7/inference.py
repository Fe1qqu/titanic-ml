"""Pickleable worker functions used by joblib's loky process backend."""

import numpy as np
import pandas as pd


def transform_chunk(rows, preprocessor) -> np.ndarray:
    frame = pd.DataFrame(rows)
    features = preprocessor.transform(frame)
    return np.asarray(features, dtype=np.float32)
