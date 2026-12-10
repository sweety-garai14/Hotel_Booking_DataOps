
from prefect import flow, task, get_run_logger

from preprocessing import preprocess_data
from eda import run_eda


@task(name="Data Preprocessing")
def preprocessing_task():

    logger = get_run_logger()

    logger.info("Starting data preprocessing.")

    preprocess_data()

    logger.info("Data preprocessing completed successfully.")


@task(name="Exploratory Data Analysis")
def eda_task():

    logger = get_run_logger()

    logger.info("Starting exploratory data analysis.")

    run_eda()

    logger.info("Exploratory data analysis completed successfully.")


@flow(
    name="Hotel Booking DataOps Pipeline",
    log_prints=True
)
def hotel_booking_pipeline():

    logger = get_run_logger()

    logger.info("Hotel Booking DataOps Pipeline started.")

    # Task 1: Preprocessing
    preprocessing_task()

    # Task 2: Exploratory Data Analysis
    eda_task()

    logger.info("Hotel Booking DataOps Pipeline completed successfully.")


if __name__ == "__main__":
    hotel_booking_pipeline.serve(
        name="hotel-booking-every-2-minutes",
        interval=120,
        description="Automated hotel booking preprocessing and EDA pipeline"
    )