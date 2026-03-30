from __future__ import annotations

import importlib
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ecg_arrhythmia.data.label_mapping import AAMI_CLASSES


DEFAULT_CLASS_ORDER = sorted(AAMI_CLASSES)


def build_label_index(classes_ordered: Sequence[str] | None = None) -> Dict[str, int]:
    """
    Build a stable mapping from AAMI class label to integer index.

    By default, the order is alphabetical and matches dataset.get_class_weights():
    ['F', 'N', 'Q', 'S', 'V']
    """
    if classes_ordered is None:
        classes_ordered = DEFAULT_CLASS_ORDER
    return {label: index for index, label in enumerate(classes_ordered)}


def encode_labels(
    y: np.ndarray,
    classes_ordered: Sequence[str] | None = None,
) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    """
    Encode string labels into integer class ids.

    Parameters
    ----------
    y:
        Array of labels such as ['N', 'V', 'S', ...].
    classes_ordered:
        Fixed class order. If omitted, defaults to alphabetical AAMI order.

    Returns
    -------
    y_encoded:
        Array of shape (n_samples,) with dtype int64.
    classes_list:
        The class order used for encoding.
    label_to_index:
        Mapping from string class label to integer index.
    """
    classes_list = list(classes_ordered) if classes_ordered is not None else list(DEFAULT_CLASS_ORDER)
    label_to_index = build_label_index(classes_list)

    unknown_labels = sorted(set(y.tolist()) - set(classes_list))
    if unknown_labels:
        raise ValueError(f"Unknown labels encountered during encoding: {unknown_labels}")

    y_encoded = np.array([label_to_index[label] for label in y.tolist()], dtype=np.int64)
    return y_encoded, classes_list, label_to_index


def decode_labels(y_encoded: np.ndarray, classes_ordered: Sequence[str]) -> np.ndarray:
    """
    Decode integer class ids back to string labels.
    """
    classes_list = list(classes_ordered)
    if y_encoded.ndim != 1:
        raise ValueError(f"Expected 1D encoded labels, got shape {y_encoded.shape}")

    try:
        return np.array([classes_list[int(index)] for index in y_encoded], dtype=str)
    except IndexError as exc:
        raise ValueError("Encoded labels contain indices outside class range") from exc


def add_channel_dimension(X: np.ndarray) -> np.ndarray:
    """
    Reshape ECG windows from (n_samples, window_len) to (n_samples, 1, window_len).
    """
    if X.ndim != 2:
        raise ValueError(f"Expected X with shape (n_samples, window_len), got {X.shape}")
    return X[:, np.newaxis, :].astype(np.float32, copy=False)


def prepare_numpy_inputs(
    X: np.ndarray,
    y: np.ndarray,
    classes_ordered: Sequence[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, int]]:
    """
    Prepare NumPy arrays for 1D CNN input.

    Returns X with channel dimension and y as int64 indices.
    """
    X_cnn = add_channel_dimension(X)
    y_encoded, classes_list, label_to_index = encode_labels(y, classes_ordered=classes_ordered)
    return X_cnn, y_encoded, classes_list, label_to_index


def prepare_torch_tensors(
    X: np.ndarray,
    y: np.ndarray,
    classes_ordered: Sequence[str] | None = None,
):
    """
    Prepare PyTorch tensors for 1D CNN input.

    Returns
    -------
    X_tensor:
        Float tensor of shape (n_samples, 1, window_len).
    y_tensor:
        Long tensor of shape (n_samples,).
    classes_list:
        Class order used for encoding.
    label_to_index:
        Mapping from string class label to integer index.
    """
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "PyTorch is not installed. Install torch before calling prepare_torch_tensors()."
        ) from exc

    X_cnn, y_encoded, classes_list, label_to_index = prepare_numpy_inputs(
        X, y, classes_ordered=classes_ordered
    )
    X_tensor = torch.from_numpy(X_cnn)
    y_tensor = torch.from_numpy(y_encoded)
    return X_tensor, y_tensor, classes_list, label_to_index