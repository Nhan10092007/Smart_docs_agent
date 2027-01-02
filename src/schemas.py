from pydantic import BaseModel, Field
from enum import StrEnum
from datetime import date

class Priority(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class TaskItem(BaseModel):
    name: str = Field(description = "Concise, action-oriented title of the task.")
    priority: Priority = Field(description = "The priority level of the task include 'low', 'medium' and 'high' with default is medium.", default = Priority.MEDIUM)
    deadline: date | None = Field(description = "The deadline date of the task with format: YYYY-MM-DD", default = None)
    source_doc: str = Field(description = "The file name of the source documentation.")

class TaskList(BaseModel):
    tasks: list[TaskItem] = Field(default_factory = list, description = "The list of tasks extracted from the documentations.")
