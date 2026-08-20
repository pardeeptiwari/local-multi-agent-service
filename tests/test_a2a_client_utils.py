from types import SimpleNamespace

from a2a_agents.client_utils import response_task


class Envelope:
    def __init__(self, task):
        self.task = task

    def HasField(self, name):
        return name == "task"


def test_unwraps_v1_send_message_response_task():
    task = SimpleNamespace(artifacts=["result"])
    assert response_task(Envelope(task)) is task


def test_accepts_direct_task_for_sdk_compatibility():
    task = SimpleNamespace(artifacts=[])
    assert response_task(task) is task
