import logging
import pathlib
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from features.feature_defines import feature_build
PARAMS_PATH = pathlib.Path(__file__).resolve().parent.parent.parent / "params.yaml"
def load_params(path=PARAMS_PATH):
    with open(path, "r") as f:
        return yaml.safe_load(f)
PARAMS = load_params()
GENERAL = PARAMS["general"]
CFG = PARAMS["build_features"]
# Create the log folder first, otherwise FileHandler crashes if it is missing
log_file = PARAMS_PATH.parent / CFG["log_file"]
log_file.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=getattr(logging, CFG.get("log_level", "INFO")),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file),logging.StreamHandler()])
logger = logging.getLogger(__name__)
logger.info("Loaded params from: %s", PARAMS_PATH)

def load_data(file_path):
    try:
        logger.info("Loading data from: %s", file_path)
        df = pd.read_csv(file_path)
        logger.info("Data loaded successfully. Shape: %s", df.shape)
        return df
    except FileNotFoundError:
        logger.exception("File not found: %s", file_path)
        raise
    except pd.errors.EmptyDataError:
        logger.exception("The CSV file is empty.")
        raise
    except Exception:
        logger.exception("Unexpected error while loading data.")
        raise


def split_data(df, test_split, seed):
    try:
        logger.info(
            "Splitting data into train and test sets (test_size=%s, seed=%s).",
            test_split, seed,
        )
        train_df, test_df = train_test_split(df, test_size=test_split, random_state=seed)
        logger.info(
            "Data split successful. Train: %s, Test: %s", train_df.shape, test_df.shape
        )
        return train_df, test_df
    except Exception:
        logger.exception("Error occurred while splitting data.")
        raise
def save_data(train, test, output_path, train_file, test_file):
    try:
        output_path = pathlib.Path(output_path)
        logger.info("Saving processed data to: %s", output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        train.to_csv(output_path / train_file, index=False)
        test.to_csv(output_path / test_file, index=False)
        logger.info("Train and test datasets saved successfully.")
    except Exception:
        logger.exception("Error occurred while saving datasets.")
        raise
if __name__ == "__main__":
    try:
        logger.info("Starting building features.")
        home_dir = PARAMS_PATH.parent
        data_path = home_dir.joinpath(*CFG["raw_path"])
        output_path = home_dir.joinpath(*CFG["output_path"])

        df = load_data(data_path)
        train_data, test_data = split_data(df, CFG["test_split"], GENERAL["seed"])

        logger.info("Applying feature engineering.")
        train_data = feature_build(train_data)
        test_data = feature_build(test_data)
        logger.info("Feature engineering completed successfully.")

        save_data(train_data, test_data, output_path, CFG["train_file"], CFG["test_file"])
        logger.info("Feature building completed successfully.")
    except Exception:
        logger.exception("Feature building failed.")
        raise