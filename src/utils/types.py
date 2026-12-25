"""Type definitions."""

from datetime import date, datetime
from typing import Dict, TypeAlias

import numpy as np
import pandas as pd

DictFrame = Dict[str, pd.DataFrame]
Frame: TypeAlias = pd.DataFrame
Series: TypeAlias = pd.Series
Time: TypeAlias = date | datetime | pd.Timestamp | np.datetime64
