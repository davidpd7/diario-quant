"""Tests for loader."""

from pathlib import Path

import pandas as pd
import pytest

from data.data_file import DataFile
from data.loader.loader import CSVFileInput, Loader, ParquetFileInput


@pytest.fixture
def frame() -> pd.DataFrame:
    """Provide a small DataFrame with a DatetimeIndex and two numeric columns."""
    return pd.DataFrame(
        {"col1": [1, 2], "col2": [3.5, 4.5]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )


class TestFileInput:
    """Tests for the shared FileInput behaviour (path handling and existence checks)."""

    def test_exists_reflects_file_presence(self, tmp_path):
        """Exists reflects file presence."""
        file_input = CSVFileInput(DataFile(tmp_path, "data.csv"))
        assert not file_input.exists()

        (tmp_path / "data.csv").write_text("a\n1\n")

        assert file_input.exists()

    @pytest.mark.parametrize("input_class", [CSVFileInput, ParquetFileInput])
    def test_stores_data_file(self, tmp_path: Path, input_class: type[CSVFileInput] | type[ParquetFileInput]) -> None:
        """Keep the supplied DataFile as the source of the input path."""
        data_file = DataFile(tmp_path, "data.parquet")

        file_input = input_class(data_file)

        assert file_input.data_file is data_file
        assert file_input.data_file.full_path == tmp_path / "data.parquet"


class TestCSVFileInput:
    """Tests for reading CSV files with CSVFileInput."""

    def test_reads_with_default_options(self, tmp_path):
        """Reads with default options."""
        (tmp_path / "data.csv").write_text("a,b\n1,2\n3,4\n")

        result = CSVFileInput(DataFile(tmp_path, "data.csv")).read()

        pd.testing.assert_frame_equal(result, pd.DataFrame({"a": [1, 3], "b": [2, 4]}))

    def test_custom_delimiter(self, tmp_path):
        """Custom delimiter."""
        (tmp_path / "data.csv").write_text("a;b\n1;2\n")

        result = CSVFileInput(DataFile(tmp_path, "data.csv"), delimiter=";").read()

        assert list(result.columns) == ["a", "b"]
        assert result.iloc[0].tolist() == [1, 2]

    def test_index_col(self, tmp_path):
        """Index col."""
        (tmp_path / "data.csv").write_text("Date,a\nx,1\ny,2\n")

        result = CSVFileInput(DataFile(tmp_path, "data.csv"), index_col=0).read()

        assert result.index.tolist() == ["x", "y"]
        assert list(result.columns) == ["a"]

    def test_round_trips_written_csv(self, tmp_path, frame):
        """Round trips written CSV."""
        frame.to_csv(tmp_path / "data.csv")

        result = CSVFileInput(DataFile(tmp_path, "data.csv"), index_col=0).read()

        assert result["col1"].tolist() == [1, 2]
        assert result.index.tolist() == ["2024-01-01", "2024-01-02"]


class TestParquetFileInput:
    """Tests for reading Parquet files with ParquetFileInput."""

    def test_round_trips_written_parquet(self, tmp_path, frame):
        """Round trips written parquet."""
        frame.to_parquet(tmp_path / "data.parquet")

        result = ParquetFileInput(DataFile(tmp_path, "data.parquet")).read()

        pd.testing.assert_frame_equal(result, frame, check_freq=False)


class TestLoader:
    """Tests for Loader, which validates and delegates to a FileInput."""

    def test_load_returns_file_contents(self, tmp_path, frame):
        """Load returns file contents."""
        frame.to_parquet(tmp_path / "data.parquet")

        result = Loader(ParquetFileInput(DataFile(tmp_path, "data.parquet"))).load()

        pd.testing.assert_frame_equal(result, frame, check_freq=False)

    def test_load_raises_for_missing_file_with_path_in_message(self, tmp_path):
        """Load raises for missing file with path in message."""
        loader = Loader(CSVFileInput(DataFile(tmp_path, "missing.csv")))

        with pytest.raises(FileNotFoundError, match="missing.csv"):
            loader.load()

    def test_load_does_not_read_when_file_is_missing(self):
        """Load does not read when file is missing."""
        class Fake:
            """Minimal FileInput stand-in used to test Loader in isolation."""

            data_file = DataFile(Path("nowhere"), "x")
            read_called = False

            def exists(self):
                """Report the configured file existence."""
                return False

            def read(self):
                """Return the configured data."""
                self.read_called = True

        fake = Fake()

        with pytest.raises(FileNotFoundError):
            Loader(fake).load()

        assert not fake.read_called

    def test_load_delegates_to_any_file_input(self):
        """Load delegates to any file input."""
        expected = pd.DataFrame({"a": [1]})

        class Fake:
            """Minimal FileInput stand-in used to test Loader in isolation."""

            data_file = DataFile(Path("p"), "f")

            def exists(self):
                """Report the configured file existence."""
                return True

            def read(self):
                """Return the configured data."""
                return expected

        assert Loader(Fake()).load() is expected
