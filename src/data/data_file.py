from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DataFile:
    """A file identified by its directory and filename."""

    directory: Path
    filename: str

    def __post_init__(self) -> None:
        # Normalize the directory, including strings passed at runtime.
        object.__setattr__(self, "directory", Path(self.directory))

        if (
            not self.filename
            or self.filename in {".", ".."}
            or Path(self.filename).name != self.filename
            or "\0" in self.filename
        ):
            raise ValueError("filename must be a single filename, not a path")

    @property
    def full_path(self) -> Path:
        return Path(self.directory, self.filename)