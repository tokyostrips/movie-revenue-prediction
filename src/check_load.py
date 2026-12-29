# Prints the row counts and a sample so you can check the data at each stage.
from src.features import clean, load_raw, parse
from src.spark_session import get_spark


def main():
    spark = get_spark("check-load")
    movies, credits = load_raw(spark)
    print("Raw movies:", movies.count(), "| raw credits:", credits.count())

    joined = parse(movies, credits)
    print("After join:", joined.count())

    cleaned = clean(joined)
    print("After cleaning (usable films):", cleaned.count())
    cleaned.select("id", "title", "budget", "revenue", "release_date").show(5, truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()