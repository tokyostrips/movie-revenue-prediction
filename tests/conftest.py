# Shares one Spark session across all tests, to keep them fast.
import pytest

from src.spark_session import get_spark


@pytest.fixture(scope="session")
def spark():
    session = get_spark("tests")
    yield session
    session.stop()