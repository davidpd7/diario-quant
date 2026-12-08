"""Read tabular datasets from CSV and Parquet files through interchangeable inputs."""

from pathlib import Path
from typing import Protocol
import logging

import pandas as pd

from data.data_file import DataFile

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)



class FileInput(Protocol):
    """Describe a filesystem input with a shared existence check.

    Attributes:
        data_file: DataFile object containing the directory and filename.

    Example:
        >>> source = CSVFileInput(DataFile(Path("data"), "prices.csv"))
        >>> source.data_file.filename
        'prices.csv'
    """
    def __init__(self, data_file: DataFile):

        """
        Initialize a FileInput instance with the given path and filename.

        Args:
            data_file (DataFile): DataFile object containing the directory and filename.
        """

        self.data_file = data_file


    def exists(self) -> bool:
        """
        Check if the file exists at the specified path and filename.

        Returns:
            bool: True if the file exists, False otherwise.
        """
        return self.data_file.full_path.exists()
    
    def read(self) -> pd.DataFrame:
        """Read the configured file into a DataFrame; concrete inputs supply the implementation."""
        ...

class CSVFileInput(FileInput):
    """Read CSV files using pandas without automatic date parsing.

    Attributes:
        delimiter: Field separator passed to pandas.
        index_col: Column position used as the index, or None for a default index.
        data_file: DataFile object containing the output directory and filename.

    Example:
        >>> source = CSVFileInput(DataFile(Path("data"), "prices.csv"), index_col=0)
    """
    def __init__(self, data_file: DataFile, delimiter: str = ',', index_col: int | None = None):
        """
        Initialize a CSVFileInput instance with the given path and filename.

        Args:
            data_file (DataFile): DataFile object containing the output directory and filename.
            delimiter (str, optional): The delimiter used in the CSV file. Defaults to ','.
            index_col (int | None, optional): The column to set as the index of the DataFrame. Defaults to None.
        """
        super().__init__(data_file)
        self.delimiter = delimiter
        self.index_col = index_col

    def read(self) -> pd.DataFrame:
        """
        Read the CSV file and return its contents as a pandas DataFrame.

        Returns:
            pd.DataFrame: The contents of the CSV file.
        """
        return pd.read_csv(
            self.data_file.full_path,
            delimiter=self.delimiter, 
            index_col=self.index_col
        )

class ParquetFileInput(FileInput):
    """Read Parquet files while preserving pandas metadata when available.

    Attributes:
        data_file: DataFile object containing the output directory and filename.

    Example:
        >>> source = ParquetFileInput(DataFile(Path("data"), "prices.parquet"))
    """
    def __init__(self, data_file: DataFile):
        """
        Initialize a ParquetFileInput instance with the given path and filename.

        Args:
            data_file (DataFile): DataFile object containing the output directory and filename.
        """
        super().__init__(data_file)

    def read(self) -> pd.DataFrame:
        """
        Read the Parquet file and return its contents as a pandas DataFrame.

        Returns:
            pd.DataFrame: The contents of the Parquet file.
        """
        return pd.read_parquet(self.data_file.full_path)
    
class Loader:

    """Check file existence before delegating to a configured input.

    Attributes:
        file_input: Input object responsible for checking and reading the file.

    Example:
        >>> loader = Loader(CSVFileInput(DataFile(Path("data"), "prices.csv")))
        >>> if DATA_FILE.full_path.exists():
        >>>     loader = Loader(CSVFileInput(DATA_FILE))
    """
    def __init__(self, file_input: FileInput):
        """
        Initialize a Loader instance with the given FileInput.

        Args:
            file_input (FileInput): An instance of a class implementing the FileInput protocol.
        """
        self.file_input = file_input

    def load(self) -> pd.DataFrame:
        """
        Load data after the configured input reports that its file exists.

        Returns:
            pd.DataFrame: The contents returned by the configured reader.

        Raises:
            FileNotFoundError: If the input path does not exist.
            OSError: If the existing path cannot be read. Parsing errors from the reader propagate.
            Exception: If any other error occurs during the reading process.
        """
        if not self.file_input.exists():
            raise FileNotFoundError(f"File not found: {self.file_input.data_file.full_path}")
        try:
            df = self.file_input.read()
            log.info(f"Loaded file: {self.file_input.data_file.full_path}")
            return df
        except Exception as e:
            log.error(f"Failed to read file: {self.file_input.data_file.full_path}")
            raise e

