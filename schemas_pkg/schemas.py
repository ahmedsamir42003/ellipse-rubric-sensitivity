from enum import Enum
from pydantic import BaseModel, ConfigDict, Field

CRITERIA = ["Cohesion", "Syntax", "Vocabulary", "Phraseology",
            "Grammar", "Conventions", "Overall"]


class Condition(str, Enum):
    FULL = "full_rubric"
    NAMES = "names_only"
    SHUFFLED = "shuffled_rubric"


class EssayInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    essay_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


def score_field():
    # 1 to 5 in steps of 0.5
    return Field(ge=1, le=5, multiple_of=0.5)


class Scores(BaseModel):
    model_config = ConfigDict(extra="forbid")
    Cohesion: float = score_field()
    Syntax: float = score_field()
    Vocabulary: float = score_field()
    Phraseology: float = score_field()
    Grammar: float = score_field()
    Conventions: float = score_field()
    Overall: float = score_field()


class ModelReply(BaseModel):
    """Reply from the Colab /score endpoint."""
    text: str
    input_tokens: int
    output_cut_off: bool