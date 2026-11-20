from typing import Any, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import mode
from sklearn import base
from sklearn.base import BaseEstimator

from doptools.estimators.ad_estimators import PipelineWithAD

OUTPUTS = ("all", "avg", "preds")


class ConsensusModel(BaseEstimator):
    def __init__(self, pipelines: List[Any]) -> None:
        self.model_type: str = "R"
        self.ad_type: Optional[str] = None
        if isinstance(pipelines[0], tuple):
            self.names: List[str] = [p[0] for p in pipelines]
            self.pipelines: List[Any] = [p[1] for p in pipelines]
        else:
            self.names = ["model" + str(i + 1) for i in range(len(pipelines))]
            self.pipelines = pipelines

        if isinstance(self.pipelines[0], PipelineWithAD):
            self.ad_type = self.pipelines[0].ad_type
            if issubclass(
                self.pipelines[0].pipeline[-1].__class__, base.ClassifierMixin
            ):
                self.model_type = "C"
        else:
            if issubclass(self.pipelines[0][-1].__class__, base.ClassifierMixin):
                self.model_type = "C"

    def fit(self, X: Any, y: Optional[Iterable[Any]] = None) -> "ConsensusModel":
        for p in self.pipelines:
            p.fit(X, y)
        self.is_fitted_ = True
        return self

    @staticmethod
    def _check_output(output: str) -> None:
        if output not in OUTPUTS:
            raise ValueError(
                "Unknown output '{}'; use one of {}".format(output, ", ".join(OUTPUTS))
            )

    def _select(self, res: pd.DataFrame, output: str) -> pd.DataFrame:
        if output == "avg":
            return res[["Pred.Avg.", "Pred.StD."]]
        if output == "preds":
            return res[self.names]
        return res

    def predict(
        self,
        X: Any,
        y: Optional[Iterable[Any]] = None,
        output: str = "all",
    ) -> pd.DataFrame:
        """
        Predictions of every model plus their consensus: ``Pred.Avg.`` is the
        mean (regression) or the majority vote (classification; ties go to the
        smallest label), ``Pred.StD.`` the standard deviation of the models'
        predictions. With applicability domain, ``AD_<model>`` flags and the
        fraction of models with the sample in their AD (``%AD``) are added.

        :param output: "all", "avg" (consensus only) or "preds" (models only).
        """
        self._check_output(output)
        if self.ad_type is None:
            preds = np.array([p.predict(X) for p in self.pipelines]).T
            res = pd.DataFrame(preds, columns=self.names)
        else:
            res = pd.concat(
                [p.predict(X).reset_index(drop=True) for p in self.pipelines], axis=1
            )
            col_names = []
            for n in self.names:
                col_names += [n, "AD_" + n]
            res.columns = col_names

        model_preds = res[self.names]
        if self.model_type == "R":
            res["Pred.Avg."] = model_preds.mean(axis=1)
        else:
            res["Pred.Avg."] = mode(
                model_preds.to_numpy(), axis=1, keepdims=False
            ).mode
        # sample standard deviation; a single model has no spread (0, not NaN)
        res["Pred.StD."] = (
            model_preds.std(axis=1) if len(self.names) > 1 else 0.0
        )
        if self.ad_type is not None:
            res["%AD"] = (res[["AD_" + n for n in self.names]] > 0).sum(axis=1) / len(
                self.names
            )
        return self._select(res, output)

    def predict_within_AD(
        self, X: Any, y: Optional[Iterable[Any]] = None, output: str = "all"
    ) -> pd.DataFrame:
        """Like :meth:`predict`, keeping only samples in the AD of some model."""
        self._check_output(output)
        if self.ad_type is None:
            return self.predict(X, y, output)
        preds = self.predict(X, y, output="all")
        return self._select(preds[preds["%AD"] > 0], output)
