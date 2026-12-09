# Data tests: check the cleaned dataset is still valid before training
import pandas as pd
import pytest

DATA = "data/cw1_clean_unscaled.csv"


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(DATA, parse_dates=["timestamp_raw"])


def test_expected_columns(df):
    assert df.shape[1] == 38
    assert "failed" in df.columns and "timestamp_raw" in df.columns


def test_no_missing_values(df):
    assert df.isna().sum().sum() == 0


def test_target_is_binary(df):
    assert set(df["failed"].unique()) <= {0, 1}


def test_failure_rate_is_reasonable(df):
    rate = df["failed"].mean()
    assert 0.01 < rate < 0.30


def test_no_leakage_columns(df):
    for col in ["duration", "updated_at", "run_attempt", "conclusion", "status"]:
        assert col not in df.columns
