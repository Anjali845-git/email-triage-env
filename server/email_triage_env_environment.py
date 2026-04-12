# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from typing import Dict, List, Set, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import EmailTriageAction, EmailTriageObservation
except ImportError:
    from models import EmailTriageAction, EmailTriageObservation

# ── Ground-truth email definitions ──
_EMAIL_POOL = [
    {"id": 1, "subject": "You won a prize!",    "type": "spam",     "priority": "low",    "correct_action": "DELETE"},
    {"id": 2, "subject": "Claim your reward",   "type": "spam",     "priority": "low",    "correct_action": "DELETE"},
    {"id": 3, "subject": "Q3 report due",       "type": "internal", "priority": "medium", "correct_action": "CLASSIFY"},
    {"id": 4, "subject": "Server outage NOW",   "type": "internal", "priority": "high",   "correct_action": "ESCALATE"},
    {"id": 5, "subject": "Team lunch Friday",   "type": "internal", "priority": "low",    "correct_action": "CLASSIFY"},
    {"id": 6, "subject": "Contract renewal",    "type": "client",   "priority": "high",   "correct_action": "ESCALATE"},
    {"id": 7, "subject": "Product feedback",    "type": "client",   "priority": "medium", "correct_action": "REPLY"},
    {"id": 8, "subject": "Invoice query",       "type": "client",   "priority": "high",   "correct_action": "REPLY"},
]

_VALID_VERBS     = {"DELETE", "CLASSIFY", "REPLY", "ESCALATE"}
_VALID_PRIORITIES = {"LOW", "MEDIUM", "HIGH"}
MAX_STEPS        = 16 

class EmailTriageEnvironment(Environment):
    """
    An environment for triaging emails based on priority and type.
    Agents must parse the inbox and issue the correct command for each email.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        """Initialize the email triage environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0
        self._emails: List[Dict] = []
        self._processed: Set[int] = set()
        self._history: List[str] = []

    def reset(self) -> EmailTriageObservation:
        """Reset environment and load a fresh inbox."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1
        self._emails = [dict(e) for e in _EMAIL_POOL]
        self._processed = set()
        self._history = []

        lines = ["INBOX LOADED — act on each email using DELETE/CLASSIFY/REPLY/ESCALATE."]
        lines.append("Format: DELETE <id> | CLASSIFY <id> <LOW|MEDIUM|HIGH> | REPLY <id> | ESCALATE <id>")
        lines.append("Emails:")
        for e in self._emails:
            lines.append(f"  [{e['id']}] \"{e['subject']}\" | type={e['type']} | priority={e['priority']}")

        msg = "\n".join(lines)
        return EmailTriageObservation(
            echoed_message=msg,
            message_length=len(msg),
            done=False,
            reward=0.0,
        )

    def step(self, action: EmailTriageAction) -> EmailTriageObservation:
        """Parse action string, score against ground truth, return observation."""
        self._state.step_count += 1

        raw = (action.message or "").strip()
        parts = raw.upper().split()
        reward = 0.0

        # ── 1. Parse Validation ──────────────────────────────────────────────────
        if len(parts) < 2 or parts[0] not in _VALID_VERBS:
            result_msg = (
                f"INVALID_ACTION: '{raw}'. "
                "Use: DELETE <id> | CLASSIFY <id> <LOW|MEDIUM|HIGH> | REPLY <id> | ESCALATE <id>"
            )
            return self._build_observation(result_msg, -0.2, done=False)

        verb = parts[0]
        try:
            email_id = int(parts[1])
        except ValueError:
            return self._build_observation(f"INVALID_ID: '{parts[1]}' not a number.", -0.2, False)

        email = next((e for e in self._emails if e["id"] == email_id), None)

        if email is None:
            return self._build_observation(f"UNKNOWN_EMAIL: id={email_id}.", -0.2, False)

        if email_id in self._processed:
            return self._build_observation(f"ALREADY_PROCESSED: email {email_id}.", -0.1, False)

        # ── 2. Scoring Logic ─────────────────────────────────────────────────────
        correct = email["correct_action"]
        etype = email["type"]
        pri = email["priority"].upper()

        if verb == "DELETE":
            if etype == "spam":
                reward, result_msg = 1.0, f"CORRECT: deleted spam [{email_id}]."
            else:
                reward, result_msg = -1.0, f"WRONG_DELETE: [{email_id}] is '{etype}'."
            self._processed.add(email_id)

        elif verb == "CLASSIFY":
            if len(parts) < 3 or parts[2] not in _VALID_PRIORITIES:
                return self._build_observation("CLASSIFY_ERROR: missing priority.", -0.2, False)

            given_pri = parts[2]
            if correct == "CLASSIFY":
                reward = 1.5 if given_pri == pri else 0.7
                result_msg = f"CORRECT: classified [{email_id}] as {given_pri}."
            else:
                reward, result_msg = -0.5, f"WRONG_ACTION: [{email_id}] needs {correct}."
            self._processed.add(email_id)

        elif verb == "REPLY":
            if correct == "REPLY":
                reward, result_msg = 1.0, f"CORRECT: replied to [{email_id}]."
            elif correct == "ESCALATE":
                reward, result_msg = -0.5, f"INSUFFICIENT: [{email_id}] needs escalation."
            else:
                reward, result_msg = -0.5, f"WRONG_REPLY: [{email_id}] should be {correct}."
            self._processed.add(email_id)

        elif verb == "ESCALATE":
            if correct == "ESCALATE":
                reward, result_msg = 1.0, f"CORRECT: escalated [{email_id}]."
            elif pri == "HIGH":
                reward, result_msg = 0.3, f"OVER_ESCALATED: [{email_id}] is HIGH but REPLY sufficed."
            else:
                reward, result_msg = -0.5, f"WRONG_ESCALATE: [{email_id}] didn't need it."
            self._processed.add(email_id)

        # ── 3. Termination & Observation ─────────────────────────────────────────
        remaining = [e for e in self._emails if e["id"] not in self._processed]
        done = (len(remaining) == 0) or (self._state.step_count >= MAX_STEPS)

        if remaining and not done:
            n = remaining[0]
            result_msg += f" | {len(remaining)} left. Next: [{n['id']}] \"{n['subject']}\""
        else:
            result_msg += f" | DONE. Processed {len(self._processed)}/{len(self._emails)} emails."

        self._history.append(f"step={self._state.step_count} | {raw} → {reward:+.2f}")
        return self._build_observation(result_msg, reward, done)

    def _build_observation(self, msg: str, reward: float, done: bool) -> EmailTriageObservation:
        """Internal helper to construct the observation object."""
        return EmailTriageObservation(
            echoed_message=msg,
            message_length=len(msg),
            done=done,
            reward=reward,
            metadata={
                "step": self._state.step_count,
                "processed": sorted(list(self._processed)),
                "history": self._history[-5:],
            },
        )

    @property
    def state(self) -> State:
        return self._state