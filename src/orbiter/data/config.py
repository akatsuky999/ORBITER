from dataclasses import dataclass
from zoneinfo import ZoneInfo

CITY_CODES = {"shanghai": "sh", "jilin": "jl", "chongqing": "cq", "yantai": "yt"}


@dataclass(frozen=True)
class BuildConfig:
    city: str
    year: int = 2022
    timezone: str = "Asia/Shanghai"
    train_ratio: float = 0.8
    permutation_seed: int = 0
    location_source: str = "stop"

    def __post_init__(self) -> None:
        if self.city not in CITY_CODES:
            raise ValueError(
                f"unsupported city: {self.city}; choose from {tuple(CITY_CODES)}"
            )
        if not 0 < self.train_ratio < 1:
            raise ValueError("train_ratio must be strictly between zero and one")
        if self.location_source not in {"stop", "safe_pickup_gps"}:
            raise ValueError("location_source must be stop or safe_pickup_gps")
        ZoneInfo(self.timezone)
