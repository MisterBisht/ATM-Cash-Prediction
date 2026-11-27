"""
Tests for the cleaning rules. They build a tiny table inside the test,
so they do not need train.csv (the CSVs are not in git).
"""
import pandas as pd
import pytest

from src.atm_prediction.cleaning import clean_train, normalize_atm_type
from src.atm_prediction.utils import psi


def make_rows():
    return pd.DataFrame({
        "record_id": ["R1", "R2", "R3"],
        "area": ["Market", "Highway", "Residential"],
        "distance_to_market_km": [2500.0, 2.5, 1.0],   # R1 is in metres
        "atm_type": ["MALL ", "sta.", "bank branch"],
        "withdrawal_thousand_rs": [500.0, 6000.0, 450.0],  # R2 has an extra zero
    })


def test_market_distance_converted_to_km():
    df = clean_train(make_rows())
    assert df["distance_to_market_km"].tolist() == [2.5, 2.5, 1.0]


def test_target_typo_divided_by_10():
    df = clean_train(make_rows())
    assert df["withdrawal_thousand_rs"].tolist() == [500.0, 600.0, 450.0]


def test_atm_type_spellings_merged():
    df = clean_train(make_rows())
    assert df["atm_type"].tolist() == ["mall", "standalone", "bank_branch"]


@pytest.mark.parametrize("raw", ["Standalone", " standalone", "STANDALONE", "sta."])
def test_normalize_atm_type(raw):
    assert normalize_atm_type(raw) == "standalone"


def test_cleaning_does_not_change_input():
    rows = make_rows()
    clean_train(rows)
    assert rows["withdrawal_thousand_rs"].tolist() == [500.0, 6000.0, 450.0]


def test_psi_zero_for_same_data_and_large_for_shifted_data():
    old = pd.Series(range(100))
    assert psi(old, old) == pytest.approx(0, abs=1e-6)
    assert psi(old, old + 100) > 0.25      # everything moved -> big drift
