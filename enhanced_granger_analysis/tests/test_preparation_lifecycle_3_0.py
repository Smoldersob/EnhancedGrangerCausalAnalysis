import numpy as np
import pandas as pd

from ..core.data.analysis_roles import VariableRoles
from ..preprocessing.configuration.preparation import DataPreparationConfig
from ..preprocessing.missing import ConstantImputer
from ..preprocessing.pipeline import DataPreparer
from ..preprocessing.prepare_data import prepare_data


def _frame() -> pd.DataFrame:
    values = np.arange(20, dtype=float)
    imputed_cause = values.copy()
    imputed_cause[4] = np.nan
    return pd.DataFrame({
        "x": imputed_cause,
        "z": values,
        "y": values**2,
    })


def test_public_preparation_paths_impute_before_removing_duplicates() -> None:
    config = DataPreparationConfig(
        lag_config={"max_lag": 2},
        stationarity=None,
        missing_value_imputer=ConstantImputer(value=4.0),
        x_scaler=None,
        y_scaler=None,
    )
    roles = VariableRoles(
        effects=("y",),
        causes=("x", "z"),
        tested_causes=("x", "z"),
    )

    preparer = DataPreparer(config=config).fit(_frame(), roles=roles)
    transformed = preparer.transform(_frame())
    convenience_result = prepare_data(
        _frame(),
        causes=("x", "z"),
        tested_causes=("x", "z"),
        effects=("y",),
        lag_config={"max_lag": 2},
        stationarity=None,
        missing_value_imputer=ConstantImputer(value=4.0),
        x_scaler=None,
        y_scaler=None,
    )

    assert preparer.prepared_data_.removed_variables["z"].reason == "duplicate"
    assert preparer.prepared_data_.removed_variables["z"].retained_variable == "x"
    assert transformed.feature_layout == preparer.prepared_data_.feature_layout
    assert convenience_result.feature_layout == preparer.prepared_data_.feature_layout
    np.testing.assert_array_equal(transformed.X_raw, convenience_result.X_raw)
