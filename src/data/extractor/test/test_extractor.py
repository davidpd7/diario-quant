"""Tests for extractor."""

from pathlib import Path

import pandas as pd
import pytest

from data.data_file import DataFile
from data.extractor.extractor import (
    CSVFileOutput,
    Exporter,
    FileOutput,
    ParquetFileOutput,
)

pytest.importorskip("pyarrow")


@pytest.fixture
def frame() -> pd.DataFrame:
    """Provide a small DataFrame with a DatetimeIndex and two numeric columns."""
    return pd.DataFrame(
        {"col1": [1, 2], "col2": [3.5, 4.5]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )


class TestFileOutput:
    """Tests for the FileOutput base class."""

    @pytest.mark.parametrize("output_class", [FileOutput, CSVFileOutput, ParquetFileOutput])
    def test_stores_data_file(self, tmp_path: Path, output_class: type[FileOutput]) -> None:
        """Keep the supplied DataFile as the source of the output path."""
        data_file = DataFile(tmp_path, "data.csv")

        output = output_class(data_file)

        assert output.data_file is data_file
        assert output.data_file.full_path == tmp_path / "data.csv"

    def test_base_write_is_abstract(self, tmp_path, frame):
        """Base write is abstract."""
        with pytest.raises(NotImplementedError):
            FileOutput(DataFile(tmp_path, "data.csv")).write(frame)


class TestCSVFileOutput:
    """Tests for writing CSV files with CSVFileOutput."""

    def test_write_without_index_by_default(self, tmp_path, frame):
        """Write without index by default."""
        output = CSVFileOutput(DataFile(tmp_path, "data.csv"))

        output.write(frame)

        written = pd.read_csv(output.data_file.full_path)
        assert list(written.columns) == ["col1", "col2"]
        assert written["col1"].tolist() == [1, 2]

    def test_write_with_index_round_trips(self, tmp_path, frame):
        """Write with index round trips."""
        output = CSVFileOutput(DataFile(tmp_path, "data.csv"), index=True)

        output.write(frame)

        written = pd.read_csv(output.data_file.full_path, index_col=0, parse_dates=True)
        pd.testing.assert_frame_equal(written, frame, check_freq=False)

    def test_rejects_non_dataframe(self, tmp_path):
        """Rejects non DataFrame."""
        with pytest.raises(ValueError, match="DataFrame"):
            CSVFileOutput(DataFile(tmp_path, "data.csv")).write([1, 2, 3])


class TestParquetFileOutput:
    """Tests for writing Parquet files with ParquetFileOutput."""

    def test_write_round_trips(self, tmp_path, frame):
        """Write round trips."""
        output = ParquetFileOutput(DataFile(tmp_path, "data.parquet"))

        output.write(frame)

        pd.testing.assert_frame_equal(pd.read_parquet(output.data_file.full_path), frame, check_freq=False)

    def test_rejects_non_dataframe(self, tmp_path):
        """Rejects non DataFrame."""
        with pytest.raises(ValueError, match="DataFrame"):
            ParquetFileOutput(DataFile(tmp_path, "data.parquet")).write(pd.Series([1, 2]))


class TestExporter:
    """Tests for Exporter, which prepares the output directory and writes through a FileOutput."""

    def test_export_writes_through_the_output_object(self, tmp_path: Path, frame: pd.DataFrame) -> None:
        """Export writes to the DataFile destination and returns the original frame."""
        output = ParquetFileOutput(DataFile(tmp_path, "data.parquet"))

        result = Exporter(output).export(frame)

        assert result is frame
        pd.testing.assert_frame_equal(pd.read_parquet(output.data_file.full_path), frame, check_freq=False)

    def test_export_creates_missing_output_directory(self, tmp_path: Path, frame: pd.DataFrame) -> None:
        """Export creates the DataFile directory, including missing parents."""
        output = CSVFileOutput(DataFile(tmp_path / "nested" / "dir", "data.csv"))

        Exporter(output).export(frame)

        assert output.data_file.full_path.is_file()

    def test_export_overwrites_existing_file(self, tmp_path: Path, frame: pd.DataFrame) -> None:
        """Export replaces the contents of an existing destination file."""
        output = CSVFileOutput(DataFile(tmp_path, "data.csv"))
        exporter = Exporter(output)

        exporter.export(frame)
        exporter.export(frame.head(1))

        assert len(pd.read_csv(output.data_file.full_path)) == 1

    def test_export_delegates_to_any_file_output(self, tmp_path: Path, frame: pd.DataFrame) -> None:
        """Export passes the original frame to a custom output writer."""
        class Recording(FileOutput):
            """FileOutput stub that records the data it receives instead of writing it."""

            def __init__(self, data_file: DataFile) -> None:
                """Store the destination and prepare to record the written data."""
                super().__init__(data_file)
                self.received: pd.DataFrame | None = None

            def write(self, data: pd.DataFrame) -> None:
                """Record the data instead of writing it."""
                self.received = data

        output = Recording(DataFile(tmp_path, "x.out"))

        Exporter(output).export(frame)

        assert output.received is frame
