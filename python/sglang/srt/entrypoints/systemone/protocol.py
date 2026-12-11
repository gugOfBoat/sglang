"""Pydantic models for the System One decision API.

Follows the published System One OpenAPI 0.2.0 request and response shapes:
a state, a map of noul, choice, and score questions keyed by caller ids, and
one answer per question id.
"""

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    ValidationInfo,
    field_validator,
)
from pydantic.json_schema import SkipJsonSchema

from sglang.srt.entrypoints.openai.protocol import (
    DecisionImage,
    DecisionText,
    RequiredDecisionText,
    check_option_names,
    is_blank_decision_text,
)

# The documented maximum. Options beyond 26 get two-letter labels, checked per request.
MAX_CHOICE_OPTIONS = 255
# Levels are labeled 0 to 9, so at most 10.
MAX_SCORE_LEVELS = 10


class _Question(BaseModel):
    # Misspelled keys inside a question would otherwise answer a different question.
    model_config = ConfigDict(extra="forbid")

    instructions: Optional[DecisionText] = None


class SystemOneNoulCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid")

    true: Optional[DecisionText] = None
    false: Optional[DecisionText] = None


class SystemOneNoulQuestion(_Question):
    type: Literal["noul"]
    criteria: Optional[SystemOneNoulCriteria] = None


class SystemOneChoiceQuestion(_Question):
    type: Literal["choice"]
    criteria: Dict[str, Optional[DecisionText]] = Field(
        min_length=1, max_length=MAX_CHOICE_OPTIONS
    )

    @field_validator("criteria")
    @classmethod
    def _option_names_distinct(cls, criteria):
        check_option_names(criteria)
        return criteria


class SystemOneScoreQuestion(_Question):
    type: Literal["score"]
    criteria: List[RequiredDecisionText] = Field(
        min_length=1, max_length=MAX_SCORE_LEVELS
    )


SystemOneQuestion = Annotated[
    Union[SystemOneNoulQuestion, SystemOneChoiceQuestion, SystemOneScoreQuestion],
    Field(discriminator="type"),
]


class SystemOneRequest(BaseModel):
    # Unknown top-level fields are ignored, as the published schema allows.
    state: DecisionText
    # SGLang extension, using the native chat image format or its url alone.
    images: List[DecisionImage] = Field(default_factory=list)
    model: str
    questions: Dict[str, SystemOneQuestion] = Field(min_length=1)
    # SGLang extension, for chat templates whose reasoning toggle needs a kwarg.
    chat_template_kwargs: Dict[str, Any] = Field(default_factory=dict)
    # The published schema's media entries. Nothing reads them, so they are
    # refused by name, since ignoring them would pass an image unread. Hidden
    # from the schema.
    assets: SkipJsonSchema[Any] = None

    # /v1/decisions fields, which would change the answers if honored or ignored.
    # Declared only to refuse them by name, and hidden from the schema.
    temperature: SkipJsonSchema[Any] = None
    prompt_format_version: SkipJsonSchema[Any] = None
    return_prompt_token_ids: SkipJsonSchema[Any] = None

    @field_validator("temperature", "prompt_format_version", "return_prompt_token_ids")
    @classmethod
    def _refuse_decisions_fields(cls, value, info: ValidationInfo):
        if value is not None:
            raise ValueError(
                f"{info.field_name} is not part of this API, use /v1/decisions for it"
            )
        return value


# Levels of objects and arrays in a state, instructions or criteria value. The value
# inside the innermost one is not a level: 64 objects around a string are accepted,
# 65 are refused, as OpenRouter's System One API measures.
MAX_NESTING_DEPTH = 64


def nesting_too_deep(request: "SystemOneRequest") -> Optional[str]:
    """The name of the first state, instructions or criteria value nested past the
    limit, or None."""
    fields = [("state", request.state)]
    for question_id, question in request.questions.items():
        fields.append((f"questions.{question_id}.instructions", question.instructions))
        criteria = question.criteria
        if isinstance(criteria, SystemOneNoulCriteria):
            criteria = [criteria.true, criteria.false]
        elif isinstance(criteria, dict):
            criteria = list(criteria.values())
        # Each description is a value of its own, not a level of the criteria.
        for description in criteria or []:
            fields.append((f"questions.{question_id}.criteria", description))
    for name, value in fields:
        # Walked with a stack, since a value can be as deep as the parser allows.
        stack = [(value, 0)]
        while stack:
            node, depth = stack.pop()
            if isinstance(node, dict):
                children = node.values()
            elif isinstance(node, list):
                children = node
            else:
                continue
            if depth + 1 > MAX_NESTING_DEPTH:
                return name
            stack.extend((child, depth + 1) for child in children)
    return None


def noul_without_text(request: "SystemOneRequest") -> Optional[str]:
    """The id of the first noul question with nothing to decide on, or None.

    The published schema leaves a noul question's instructions optional. A joint
    schema head then decides on the question id, but a head that renders the
    instructions itself needs them.
    """
    for question_id, question in request.questions.items():
        if not isinstance(question, SystemOneNoulQuestion):
            continue
        criteria = question.criteria or SystemOneNoulCriteria()
        if all(
            is_blank_decision_text(value)
            for value in (question.instructions, criteria.true, criteria.false)
        ):
            return question_id
    return None


class SystemOneNoulAnswer(BaseModel):
    type: Literal["noul"] = "noul"
    noul: float
    # Full-vocabulary probability of the answer labels, an SGLang extension.
    x_label_mass: float


class SystemOneChoiceAnswer(BaseModel):
    type: Literal["choice"] = "choice"
    choice: str
    confidence: float
    probabilities: Dict[str, float]
    x_label_mass: float


class SystemOneScoreAnswer(BaseModel):
    type: Literal["score"] = "score"
    score: float
    confidence: float
    legend: Dict[str, Any]
    probabilities: Dict[str, float]
    x_label_mass: float


class SystemOneUsage(BaseModel):
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt = 0


class SystemOneResponse(BaseModel):
    model: str
    answers: Dict[
        str, Union[SystemOneNoulAnswer, SystemOneChoiceAnswer, SystemOneScoreAnswer]
    ]
    usage: SystemOneUsage
