from copy import deepcopy
from typing import Any, Iterable, List, Optional, Union

import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.datasets import load_svmlight_file
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


def _samples(X: Union[DataFrame, Iterable[Any]]) -> List[Any]:
    """
    Single-sample inputs for a descriptor calculator, taken by position: a
    one-row DataFrame (for ComplexFragmentor) or a one-element list.
    """
    if isinstance(X, DataFrame):
        return [X.iloc[[i]] for i in range(len(X))]
    return [[x] for x in X]


class FragmentControl(BaseEstimator, OutlierMixin):
    """
    Applicability domain by fragment control: a sample is inside (1) if all its
    fragments were seen in training, outside (-1) otherwise. Meaningful for
    fragment descriptors (CircuS, ChyLine); with fingerprints every sample has
    the same feature names and is always inside.
    """

    def __init__(self, pipeline: Any) -> None:
        self.pipeline: Any = pipeline
        self.fragmentor: Any = deepcopy(pipeline[0])
        self.feature_names: List[str] = []
        try:
            check_is_fitted(self.pipeline)
        except NotFittedError:
            return  # fit() must be called before predict()
        self.feature_names = list(pipeline[0].get_feature_names())
        self.is_fitted_ = True

    def fit(self, X: Any, y: Optional[Iterable[Any]] = None) -> "FragmentControl":
        """Collects the training fragments (fits a copy of the calculator)."""
        self.fragmentor = deepcopy(self.pipeline[0]).fit(X)
        self.feature_names = list(self.fragmentor.get_feature_names())
        self.is_fitted_ = True
        return self

    def predict(
        self, X: Union[DataFrame, List[Any]], y: Optional[Iterable[Any]] = None
    ) -> List[int]:
        check_is_fitted(self, "is_fitted_")
        known = set(self.feature_names)
        res: List[int] = []
        for x in _samples(X):
            features = deepcopy(self.fragmentor).fit(x).get_feature_names()
            res.append(1 if set(features) <= known else -1)
        return res


class BoundingBox(BaseEstimator, OutlierMixin):
    """
    Applicability domain by bounding box: a sample is inside (1) if every
    descriptor lies within the [min, max] range of the training set.
    """

    def __init__(self, pipeline: Any) -> None:
        self.pipeline: Any = pipeline
        self.fragmentor: Any = deepcopy(pipeline[0])

    def fit(
        self,
        X: Any,
        y: Optional[Iterable[Any]] = None,
        svm_file: Optional[str] = None,
    ) -> "BoundingBox":
        """
        Takes the descriptor ranges from ``X`` or, if given, from a descriptor
        file in SVMlight format (the calculator must then be already fitted).
        """
        if svm_file is not None:
            descs = load_svmlight_file(svm_file)[0].toarray()
        else:
            descs = np.asarray(self.fragmentor.fit_transform(X), dtype=float)
        self.min_limits = descs.min(axis=0)
        self.max_limits = descs.max(axis=0)
        self.is_fitted_ = True
        return self

    def predict(
        self, X: Union[DataFrame, List[Any]], y: Optional[Iterable[Any]] = None
    ) -> List[int]:
        check_is_fitted(self, "is_fitted_")
        descs = np.asarray(self.fragmentor.transform(X), dtype=float)
        low, high = self.min_limits, self.max_limits
        pad = descs.shape[1] - len(low)
        if pad > 0:  # SVMlight files drop trailing all-zero descriptors
            low = np.pad(low, (0, pad))
            high = np.pad(high, (0, pad))
        inside = ((descs >= low) & (descs <= high)).all(axis=1)
        return [1 if v else -1 for v in inside]


AD_ESTIMATORS = {"FragmentControl": FragmentControl, "BoundingBox": BoundingBox}


class PipelineWithAD(BaseEstimator):
    """A pipeline whose predictions come with an applicability domain flag."""

    def __init__(
        self, pipeline: Any, ad_type: str, threshold: Optional[float] = None
    ) -> None:
        if ad_type not in AD_ESTIMATORS:
            raise ValueError(
                "Unknown ad_type '{}'; use one of {}".format(
                    ad_type, ", ".join(AD_ESTIMATORS)
                )
            )
        self.ad_type: str = ad_type
        self.pipeline: Any = pipeline
        self.threshold: Optional[float] = threshold
        self.ad_estimator = AD_ESTIMATORS[ad_type](self.pipeline)

    def fit(self, X: Any, y: Optional[Iterable[Any]] = None) -> "PipelineWithAD":
        self.pipeline.fit(X, y)
        self.ad_estimator.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(
        self, X: Union[DataFrame, List[Any]], y: Optional[Iterable[Any]] = None
    ) -> DataFrame:
        """``Predicted`` value and ``AD`` flag (1 inside, -1 outside) per sample."""
        return pd.DataFrame(
            {
                "Predicted": self.pipeline.predict(X),
                "AD": self.ad_estimator.predict(X),
            }
        )

    def predict_within_AD(
        self, X: Union[DataFrame, List[Any]], y: Optional[Iterable[Any]] = None
    ) -> DataFrame:
        """Predictions of the samples inside the AD, indexed by their position."""
        res = self.predict(X)
        return res.loc[res["AD"] == 1, ["Predicted"]]


__all__ = ["BoundingBox", "FragmentControl", "PipelineWithAD"]
