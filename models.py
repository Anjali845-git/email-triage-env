# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Email Triage Env Environment.

An agent triages a small inbox by sending one text command per email.
"""

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class EmailTriageAction(Action):
    """Action for the Email Triage Env environment - one triage command."""

    message: str = Field(..., description="Triage command, e.g. 'DELETE 1' or 'CLASSIFY 3 MEDIUM'")


class EmailTriageObservation(Observation):
    """Observation from the Email Triage Env environment - the inbox or the result of the last command."""

    echoed_message: str = Field(default="", description="Inbox listing or feedback on the last command")
    message_length: int = Field(default=0, description="Length of echoed_message")
