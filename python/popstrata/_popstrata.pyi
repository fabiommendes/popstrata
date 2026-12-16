from collections.abc import Callable, Sequence
from typing import Any

from numpy import uint8
from numpy.typing import NDArray

__version__: str

def infer(
    codes: NDArray[uint8],
    shape: tuple[int, int, int],
    groups: Sequence[str | None] | None,
    settings: str,
    progress: Callable[[int, int], object] | None,
) -> dict[str, Any]: ...
def main(arguments: Sequence[str]) -> int: ...
