# Runs the feature pipeline and saves the training table as Parquet.
from src.config import TRAINING_PARQUET
from src.features import build_training_table
from src.spark_session import get_spark


def main():
    spark = get_spark("build-training-table")
    df = build_training_table(spark).toPandas()
    df.to_parquet(TRAINING_PARQUET, index=False)

    print("Saved:", TRAINING_PARQUET)
    print("Shape:", df.shape)
    print("Films per release year (last 5 years):")
    print(df["release_year"].value_counts().sort_index().tail(5))
    missing = df.isna().sum()
    print(missing[missing > 0])
    spark.stop()


if __name__ == "__main__":
    main()