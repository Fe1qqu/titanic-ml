from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
)

Number = Annotated[StrictInt | StrictFloat, Field(allow_inf_nan=False)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Age: Number | None
    Fare: Number | None
    SibSp: Annotated[StrictInt, Field(ge=0, le=8)]
    Parch: Annotated[StrictInt, Field(ge=0, le=6)]
    Pclass: Annotated[StrictInt, Field(ge=1, le=3)]
    Sex: StrictStr
    Embarked: StrictStr | None

    @field_validator("Age")
    @classmethod
    def age_in_range(cls, value):
        if value is not None and not 0 <= value <= 100:
            raise ValueError("Age должно находиться в диапазоне [0, 100]")
        return value

    @field_validator("Fare")
    @classmethod
    def fare_in_range(cls, value):
        if value is not None and not 0 <= value <= 600:
            raise ValueError("Fare должно находиться в диапазоне [0, 600]")
        return value

    @field_validator("Sex")
    @classmethod
    def sex_supported(cls, value):
        if value not in {"female", "male"}:
            raise ValueError("Sex должен быть female или male")
        return value

    @field_validator("Embarked")
    @classmethod
    def embarked_supported(cls, value):
        if value is not None and value not in {"C", "Q", "S"}:
            raise ValueError("Embarked должен быть C, Q, S или null")
        return value


class PredictResponse(BaseModel):
    probability_survived: float
    prediction: int
    version_id: str


class VersionRegistration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str = Field(pattern=r"^v\d+$")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_key: str
    metrics: dict[str, float]


class VersionAction(BaseModel):
    version_id: str = Field(pattern=r"^v\d+$")
