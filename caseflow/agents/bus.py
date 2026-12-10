"""Message bus that connects the agent team.

Agents never call each other directly. They publish messages to topics; every agent that subscribes
to a topic receives the message. This keeps agents independent (each owns one job), makes the whole
conversation observable, and lets the Audit agent see everything.

Safety: each message carries a hop count, and a conversation that bounces between agents more than
MAX_HOPS times is stopped and sent to a human.
"""
from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

MAX_HOPS = 25
_ids = itertools.count(1)


@dataclass
class Message:
    topic: str
    sender: str
    case_id: str
    payload: dict = field(default_factory=dict)
    hops: int = 0
    msg_id: int = field(default_factory=lambda: next(_ids))
    reply_to: int | None = None

    def reply(self, topic: str, sender: str, payload: dict) -> "Message":
        return Message(topic, sender, self.case_id, payload, self.hops + 1, reply_to=self.msg_id)


class MessageBus:
    def __init__(self):
        self.subscribers: dict[str, list[Callable[[Message], list[Message] | None]]] = {}
        self.wildcard: list[Callable[[Message], None]] = []
        self.trace: list[Message] = []
        self.queue: deque[Message] = deque()

    def subscribe(self, topic: str, handler: Callable[[Message], list[Message] | None]) -> None:
        if topic == "*":
            self.wildcard.append(handler)
        else:
            self.subscribers.setdefault(topic, []).append(handler)

    def publish(self, msg: Message) -> None:
        self.queue.append(msg)

    def run(self) -> None:
        """Deliver messages until the team has nothing left to do."""
        while self.queue:
            msg = self.queue.popleft()
            self.trace.append(msg)
            for h in self.wildcard:
                h(msg)
            if msg.hops > MAX_HOPS:
                stop = Message("human.review", "bus", msg.case_id, {"reason": f"hop limit {MAX_HOPS} reached"},
                               msg.hops)
                self.trace.append(stop)
                for h in self.wildcard:
                    h(stop)
                continue
            for handler in self.subscribers.get(msg.topic, []):
                for out in handler(msg) or []:
                    self.queue.append(out)

    def conversation(self, case_id: str) -> list[Message]:
        return [m for m in self.trace if m.case_id == case_id]
