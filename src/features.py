# Feature pipeline in PySpark: load, parse, clean, and build features.
from pyspark.sql import Window  # noqa: F401 (used in Day 5)
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.config import CREDITS_CSV, FEATURES, MOVIES_CSV, TARGET

# The TMDB CSVs store cast, crew, and genres as JSON text.
# These schemas tell Spark which fields to read from that text.
GENRE_SCHEMA = ArrayType(StructType([
    StructField("id", IntegerType()),
    StructField("name", StringType()),
]))
CAST_SCHEMA = ArrayType(StructType([
    StructField("name", StringType()),
    StructField("order", IntegerType()),
]))
CREW_SCHEMA = ArrayType(StructType([
    StructField("name", StringType()),
    StructField("job", StringType()),
]))


def load_raw(spark):
    """Read both CSV files. Quoted text with line breaks needs multiLine."""
    reader = (
        spark.read.option("header", True)
        .option("multiLine", True)
        .option("escape", '"')
        .option("inferSchema", True)
    )
    movies = reader.csv(str(MOVIES_CSV))
    credits = reader.csv(str(CREDITS_CSV))
    return movies, credits


def parse(movies, credits):
    """Join the two tables and turn JSON text columns into arrays."""
    m = movies.select(
        F.col("id"),
        F.col("title"),
        F.col("budget").cast("double"),
        F.col("revenue").cast("double"),
        F.col("runtime").cast("double"),
        F.to_date("release_date").alias("release_date"),
        F.col("original_language"),
        F.col("homepage"),
        F.from_json("genres", GENRE_SCHEMA).alias("genres_arr"),
    )
    c = credits.select(
        F.col("movie_id").alias("id"),
        F.from_json("cast", CAST_SCHEMA).alias("cast_arr"),
        F.from_json("crew", CREW_SCHEMA).alias("crew_arr"),
    )
    return m.join(c, on="id", how="inner")


def clean(df):
    """Keep films with positive budget and revenue, a runtime, and a date."""
    return (
        df.filter(
            (F.col("budget") > 0)
            & (F.col("revenue") > 0)
            & (F.col("runtime") > 0)
            & F.col("release_date").isNotNull()
        )
        .withColumn("log_budget", F.log1p(F.col("budget")))
        .withColumn("log_revenue", F.log1p(F.col("revenue")))
    )