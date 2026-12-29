from pydantic import BaseModel


class ModelChoice(BaseModel):
    id: str
    name: str


class PublicCatalog(BaseModel):
    default_id: str
    models: list[ModelChoice]


class Selection(BaseModel):
    chat_model_id: str
    image_model_id: str
    search_mode: str


class Options(BaseModel):
    defaults: Selection
    chat_models: list[ModelChoice]
    image_models: list[ModelChoice]
    search_modes: list[ModelChoice]
