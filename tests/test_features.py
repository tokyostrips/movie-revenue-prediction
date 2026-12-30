from datetime import date

from pyspark.sql import Row

from src.config import FEATURES
from src.features import add_history


def test_history_excludes_current_film(spark):
    """A film's history must come only from earlier films by the same person."""
    df = spark.createDataFrame([
        Row(id=1, person="A", release_date=date(2000, 1, 1), log_revenue=10.0),
        Row(id=2, person="A", release_date=date(2001, 1, 1), log_revenue=12.0),
    ])
    rows = {r["id"]: r for r in add_history(df, "dir").collect()}

    assert rows[1]["dir_prev_films"] == 0
    assert rows[1]["dir_prev_mean_log_rev"] is None
    assert rows[2]["dir_prev_films"] == 1
    assert rows[2]["dir_prev_mean_log_rev"] == 10.0


def test_no_leakage_columns_in_features():
    """Post-release signals must never be model inputs."""
    for leaky in ["popularity", "vote_count", "vote_average", "revenue"]:
        assert leaky not in FEATURES