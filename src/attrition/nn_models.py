"""Optional pytabkit classifiers using the training runner's fold split."""

from attrition.models import Model


class _PytabkitClassifier(Model):
    def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None) -> dict:
        if base_tr is not None or base_va is not None:
            raise ValueError("pytabkit classifiers do not take base margins; use glm.mode=feature instead")
        if self.params.get("n_refit"):
            raise ValueError("pytabkit n_refit must be 0 to keep validation rows out of training")

        params = {"val_metric_name": "1-auc_ovr", **self.params}
        params.update(device="cuda" if self.device == "gpu" else "cpu", random_state=self.seed)
        categorical = [name for name in self.categorical if name in X_tr.columns]
        model = self._make_estimator(params)
        model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va, cat_col_names=categorical)
        self.model = model
        return {}

    def predict(self, X, base=None):
        if base is not None:
            raise ValueError("pytabkit classifiers do not take base margins; use glm.mode=feature instead")
        return self.model.predict_proba(X)[:, 1]


class RealMLP(_PytabkitClassifier):
    def _make_estimator(self, params):
        from pytabkit import RealMLP_TD_Classifier

        return RealMLP_TD_Classifier(**params)


class TabM(_PytabkitClassifier):
    def _make_estimator(self, params):
        from pytabkit import TabM_D_Classifier

        return TabM_D_Classifier(**params)
