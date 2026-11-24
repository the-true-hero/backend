"""Adapt typed workflow results to the Redis queue's JSON contract."""

from typing import Any, Union

from backend.app.workflows import ImageWorkflows


def execute_workflow(
    workflows: ImageWorkflows, kind: str, payload: Union[str, bytes]
) -> dict[str, Any]:
    result = workflows.run(kind, payload)
    return result.model_dump(mode="json", exclude_unset=True)
