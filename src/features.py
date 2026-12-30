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

def director_table(df):
    """One row per film: its director (first listed director)."""
    return (
        df.select(
            "id", "release_date", "log_revenue",
            F.explode("crew_arr").alias("crew"),
        )
        .filter(F.col("crew.job") == "Director")
        .select(
            "id",
            F.col("crew.name").alias("person"),
            "release_date",
            "log_revenue",
        )
        .dropDuplicates(["id"])
    )


def lead_table(df):
    """One row per film: its top-billed actor (cast order 0)."""
    return (
        df.select(
            "id", "release_date", "log_revenue",
            F.explode("cast_arr").alias("member"),
        )
        .filter(F.col("member.order") == 0)
        .select(
            "id",
            F.col("member.name").alias("person"),
            "release_date",
            "log_revenue",
        )
    )


def add_history(person_df, prefix):
    """
    For each film, count the same person's EARLIER films and their average
    log revenue. The window stops just before the current row, so a film
    never uses its own revenue.
    """
    w = (
        Window.partitionBy("person")
        .orderBy("release_date", "id")
        .rowsBetween(Window.unboundedPreceding, -1)
    )
    return person_df.select(
        "id",
        F.count("id").over(w).alias(f"{prefix}_prev_films"),
        F.avg("log_revenue").over(w).alias(f"{prefix}_prev_mean_log_rev"),
    )

def build_training_table(spark):
    """Combine every step into one feature table with one row per film."""
    movies, credits = load_raw(spark)
    base = clean(parse(movies, credits)).cache()

    dirs = add_history(director_table(base), "dir")
    leads = add_history(lead_table(base), "lead")

    feat = (
        base.join(dirs, on="id", how="left")
        .join(leads, on="id", how="left")
        .withColumn("release_year", F.year("release_date"))
        .withColumn("release_month", F.month("release_date"))
        .withColumn(
            "n_genres",
            F.when(F.col("genres_arr").isNull(), 0)
            .otherwise(F.size("genres_arr")),
        )
        .withColumn(
            "cast_size",
            F.when(F.col("cast_arr").isNull(), 0)
            .otherwise(F.size("cast_arr")),
        )
        .withColumn(
            "has_homepage",
            F.when(F.trim(F.coalesce(F.col("homepage"), F.lit(""))) != "", 1)
            .otherwise(0),
        )
        .withColumn(
            "is_english",
            F.when(F.col("original_language") == "en", 1).otherwise(0),
        )
        .withColumn(
            "primary_genre",
            F.col("genres_arr").getItem(0).getField("name"),
        )
    )
    keep = ["id", "title", "release_date", "primary_genre", *FEATURES, TARGET]
    return feat.select(*keep)