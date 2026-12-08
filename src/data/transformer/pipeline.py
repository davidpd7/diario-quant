"""Compose DataFrame transformers in a defined order with contextual error reporting."""




from typing import Sequence
import pandas as pd

from data.transformer.transformer import Transformer


class TransformerPipeline:
    """Apply a sequence of DataFrame transformations in order.

    Attributes:
        steps: A list copied from the supplied sequence of transformers.

    Example:
        >>> pipeline = TransformerPipeline([])
    """
    def __init__(self, steps: Sequence[Transformer]):
        """
        Initialize a pipeline that applies several transformers in order.

        Parameters
        ----------
        steps : Sequence[Transformer]
            The transformers to apply; each receives the output of the previous one.

        Examples
        --------
        pipeline = TransformerPipeline([
            DateTimeNormalizer(),
            IndexDeduplicator(),
        ])
        dataset = pipeline.transform(prices)
        """
        self.steps = list(steps)

    def _method(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply every step sequentially.

        Parameters
        ----------
        data : pd.DataFrame
            The input DataFrame.

        Returns
        -------
        pd.DataFrame
            The output of the last step, or the input unchanged if the pipeline is empty.

        Raises
        ------
        RuntimeError
            If a step fails. The original exception is retained as the cause.
        """
        for step in self.steps:
            try:
                data = step.transform(data)
            except Exception as e:
                raise RuntimeError(f"Error applying step {step}: {e}") from e
        return data

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Run the pipeline on the given data.

        Parameters
        ----------
        data : pd.DataFrame
            The input DataFrame.

        Returns
        -------
        pd.DataFrame
            The output of the last step, or the input unchanged if the pipeline is empty.

        Raises
        ------
        RuntimeError
            If a step fails. The original exception is retained as the cause.
        """
        return self._method(data)
