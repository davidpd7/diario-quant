"""Write DataFrames to CSV or Parquet using interchangeable output objects."""

from dataclasses import dataclass
from os import path
from pathlib import Path
import logging

import pandas as pd

from data.data_file import DataFile

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

    
class FileOutput:
    """Base output storing its destination in a DataFile.

    Attributes:
        data_file: Destination directory and filename.
    """
    def __init__(self, data_file: DataFile):
        """Store the destination directory and filename without creating them.

        Args:
            data_file: DataFile object containing the output directory and filename.
        """
        self.data_file = data_file


    def write(self, data: pd.DataFrame) -> None:
        """
        Abstract method to write the given DataFrame to the file.
        Parameters
        ----------
        data : pd.DataFrame
            The DataFrame to be written to the file.
        """
        raise NotImplementedError("Subclasses must implement the write method.")

class ParquetFileOutput(FileOutput):
    """Write a DataFrame and its index to a Parquet file.

    Attributes:
        data_file: DataFile object containing the output directory and filename.

    Example:
        >>> output = ParquetFileOutput(DataFile(Path("data"), "prices.parquet"))
    """
    def __init__(self, data_file: DataFile):
        """Store the destination directory and Parquet filename."""
        super().__init__(data_file)

    def write(self, data: pd.DataFrame) -> None:
        """
        Write the given DataFrame to a Parquet file at the specified path.
        Parameters
        ----------
        data : pd.DataFrame
            The DataFrame to be written to a Parquet file.
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input data must be a pandas DataFrame.")
        data.to_parquet(self.data_file.full_path)

class CSVFileOutput(FileOutput):
    """Write a DataFrame to CSV with optional index serialization.

    Attributes:
        data_file: Destination directory and filename.
        index: Whether to serialize the DataFrame index.

    Example:
        >>> output = CSVFileOutput(DataFile(Path("data"), "prices.csv"), index=True)
    """
    def __init__(self, data_file: DataFile, index: bool = False):
        """Store the CSV destination and index serialization option.

        Args:
            data_file: DataFile object containing the output directory and filename.
            index: Whether to include row labels. Defaults to False.
        """
        super().__init__(data_file)
        self.index = index

    def write(self, data: pd.DataFrame) -> None:
        """
        Write the given DataFrame to a CSV file at the specified path.
        Parameters
        ----------
        data : pd.DataFrame
            The DataFrame to be written to a CSV file.

        Raises
        ------
        ValueError
            If data is not a pandas DataFrame.
        OSError
            If the destination cannot be written. The parent directory must already exist.
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Input data must be a pandas DataFrame.")
        data.to_csv(self.data_file.full_path, index=self.index)

    
class Exporter:
    """Prepare the parent directory and delegate serialization to an output.

    Attributes:
        output_object: Output implementation supplying the destination and writer.

    Example:
        >>> exporter = Exporter(CSVFileOutput(DataFile(Path("data"), "prices.csv"), index=True))
        >>> exporter.export(pd.DataFrame({"price": [100, 200]}))
    """
    def __init__(self, output_object: FileOutput):

        """
        Initialize the Exporter with the output object.
        Parameters
        ----------
        output_object : FileOutput
            The output object responsible for writing the data to the desired file format.
        """

        self.output_object = output_object

    def check_output_dir(self) -> None:
        """
        Ensure the output directory exists.
        If the directory does not exist, it is created along with any necessary parent directories.
        """
        self.output_object.data_file.directory.mkdir(parents=True, exist_ok=True)
        if not self.output_object.data_file.directory.exists():
            raise RuntimeError(f"Failed to create output directory: {self.output_object.data_file.directory}")

    def export(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create the parent directory, write the frame, and return the destination.

        Args:
            data: DataFrame passed to the configured output writer.

        Returns:
            pd.DataFrame: The same DataFrame that was passed in, after being written.

        Raises:
            ValueError: If the writer rejects the input.
            OSError: If directory creation or file writing fails.
            RuntimeError: If the output directory cannot be created successfully.
            Exception: If any other error occurs during the writing process.
        """
        try:
            self.check_output_dir()
            self.output_object.write(data)
            log.info(f"Data written to: {self.output_object.data_file.full_path}")
            return data
        except Exception as e:
            log.error(f"An unexpected error occurred while writing to: {self.output_object.data_file.full_path}")
            raise e

