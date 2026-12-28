"""
Declarative rules deciding which tool calls need human approval and who
may give it.

A policy is independent of any agent framework: an adapter asks
``requires_approval`` before a tool runs and ``can_decide`` before it
acts on a decision, and approval components use ``can_approve`` as their
permission hook.
"""

from __future__ import annotations

import fnmatch
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._labels import FrozenLabels, check_labels
from .state import ApprovalRequest

_Approvers = Collection[str] | Callable[[ApprovalRequest, str | None], bool]


@dataclass(frozen=True)
class ApprovalRule:
    """
    Requires approval for calls to the tools matching ``tool``.

    Parameters
    ----------
    tool
        Tool name, or a glob pattern such as ``"delete_*"``.
    when
        Predicate on the call arguments, with defaults filled in; the rule
        only applies to calls for which it returns True. None applies it
        to every call. A predicate that raises counts as True, so a broken
        predicate asks for approval rather than letting the call through.
    approvers
        Who may decide: a collection of user names, or a callable
        ``(request, user) -> bool``. ``user`` is None when the app has no
        authentication, and a callable that raises denies. None lets
        anyone decide. Only people's decisions are checked: a call that
        a deferred-call handler of the agent decides first, e.g.
        pydantic-ai-harness's ``ApprovalReviewer``, never reaches them.
    labels
        Wording of the decision actions on the approval card, queue and
        tool-call badge, e.g. ``{"deny": "Remove", "denied": "Removed"}``
        for a plan step. It is recorded on the ``ApprovalRequested``
        event, so replayed sessions show the same words. See
        ``ApprovalCard.labels`` for the keys.
    timeout
        Seconds to wait for a decision before the call is denied, with
        the reason recorded, so a run nobody attends still finishes.
        None uses the policy's ``timeout``.
    allow_for_chat
        Whether the person deciding a call may approve the tool for the
        rest of the conversation ("Allow for this chat" in the chat's
        approval menu), after which its calls under this same rule run
        without asking until the conversation ends. Off by default and
        only allowed on a rule naming one tool exactly, never a pattern,
        so each tool is opted in on its own; leave it off for tools that
        save, delete, share or publish, whose every call deserves a look.
        The policy's ``grantable`` must also accept the tool.
    """

    tool: str

    when: Callable[[dict[str, Any]], bool] | None = None

    approvers: _Approvers | None = None

    labels: Mapping[str, str] | None = None

    timeout: float | None = None

    allow_for_chat: bool = False

    def __post_init__(self):
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError(f"timeout must be a positive number of seconds, not {self.timeout!r}.")
        if self.allow_for_chat and any(c in self.tool for c in "*?["):
            raise ValueError(f"allow_for_chat needs a rule naming one tool exactly, not the pattern {self.tool!r}.")
        if self.labels is not None:
            object.__setattr__(self, "labels", FrozenLabels(check_labels(self.labels)))
        # Grants name the rule object they were given under, so a replaced rule, even one with an equal-looking
        # closure, never inherits them.
        object.__setattr__(self, "_token", uuid.uuid4().hex)

    def matches(self, tool_name: str, args: dict[str, Any] | None = None) -> bool:
        """Whether a call to ``tool_name`` with ``args`` needs approval under this rule."""
        return self._match(tool_name, args)[0]

    def _match(self, tool_name: str, args: dict[str, Any] | None) -> tuple[bool, bool]:
        """Whether the rule matches, and whether it did so without its ``when`` failing."""
        if not fnmatch.fnmatchcase(tool_name, self.tool):
            return False, True
        if self.when is None:
            return True, True
        try:
            return bool(self.when(dict(args or {}))), True
        except Exception:
            return True, False

    def permits(self, request: ApprovalRequest, user: str | None) -> bool:
        """Whether ``user`` may approve or deny ``request``."""
        if self.approvers is None:
            return True
        if callable(self.approvers):
            try:
                return bool(self.approvers(request, user))
            except Exception:
                return False
        return user is not None and user in self.approvers


class ApprovalPolicy:
    """
    An ordered list of ``ApprovalRule``s; the first matching rule decides.

    Strings are shorthand for a rule requiring approval for every call to
    that tool. Calls matching no rule need no approval from the policy,
    though tools can still ask for it themselves.

    ``timeout`` is how many seconds a call waits for a decision before it
    is denied, for every rule without a ``timeout`` of its own and for
    calls that tools put to a person themselves. None waits indefinitely.

    ``grantable`` says which tools may be approved for the rest of a chat
    at all, ``(tool_name, tool_def) -> bool``, where ``tool_def`` is the
    framework's definition of the tool (a pydantic-ai ``ToolDefinition``)
    or None when unknown. Decide from what the app trusts, such as the
    toolset or server the tool comes from, not from its name. Only a tool
    it accepts and whose rule has ``allow_for_chat`` can be; None, the
    default, accepts none, so every call is approved on its own.

    The policy decides which calls ``AgentRunner`` puts to a person. The
    agent's own deferred-call handlers, e.g. an ``ApprovalReviewer``, run
    first and decide calls without the ``approvers`` check.

    >>> policy = ApprovalPolicy([
    ...     "save_*",
    ...     ApprovalRule("run_sql", when=lambda args: not args["sql"].lower().startswith("select")),
    ...     ApprovalRule("publish", approvers={"admin"}),
    ... ])
    >>> policy.requires_approval("save_dashboard", {})
    True
    """

    def __init__(
        self, rules: Sequence[ApprovalRule | str] = (), *, timeout: float | None = None,
        grantable: Callable[[str, Any], bool] | None = None,
    ):
        if timeout is not None and timeout <= 0:
            raise ValueError(f"timeout must be a positive number of seconds, not {timeout!r}.")
        self.rules: list[ApprovalRule] = [ApprovalRule(rule) if isinstance(rule, str) else rule for rule in rules]
        self.timeout = timeout
        self.grantable = grantable
        self._revision = uuid.uuid4().hex

    def __repr__(self) -> str:
        timeout = f", timeout={self.timeout!r}" if self.timeout is not None else ""
        return f"ApprovalPolicy({self.rules!r}{timeout})"

    def timeout_for(self, tool_name: str, args: dict[str, Any] | None = None) -> float | None:
        """Seconds a call waits for a decision before it is denied, or None to wait indefinitely."""
        return self._timeout(self.rule_for(tool_name, args))

    def _timeout(self, rule: ApprovalRule | None) -> float | None:
        return rule.timeout if rule is not None and rule.timeout is not None else self.timeout

    def rule_for(self, tool_name: str, args: dict[str, Any] | None = None) -> ApprovalRule | None:
        """The first rule matching the call, if any."""
        return self._first(tool_name, args)[0]

    def _first(self, tool_name: str, args: dict[str, Any] | None) -> tuple[ApprovalRule | None, bool]:
        # Each rule's ``when`` runs once per check, so a predicate failing only sometimes cannot both ask and grant.
        for rule in self.rules:
            matched, clean = rule._match(tool_name, args)
            if matched:
                return rule, clean
        return None, True

    def requires_approval(
        self, tool_name: str, args: dict[str, Any] | None = None, *,
        grants: Collection[str] = (), scope: str | None = None, tool_def: Any = None,
    ) -> bool:
        """
        Whether a call to ``tool_name`` with ``args`` must be approved before
        it runs. ``grants`` are the approvals given for the rest of the
        conversation ``scope`` (``RunState.chat_grants``); a call needs no
        approval when its ``grant_key`` is among them.
        """
        return self._requires(self._first(tool_name, args), tool_name, grants, scope, tool_def)

    def _requires(
        self, match: tuple[ApprovalRule | None, bool], tool_name: str, grants: Collection[str], scope: str | None,
        tool_def: Any,
    ) -> bool:
        rule, clean = match
        if rule is None:
            return False
        key = self._grant_key(rule, clean, tool_name, scope, tool_def)
        return key is None or key not in grants

    def grant_key(
        self, tool_name: str, args: dict[str, Any] | None = None, scope: str | None = None, tool_def: Any = None,
    ) -> str | None:
        """
        What approving a call "for this chat" grants: the conversation
        ``scope``, this policy and the exact rule the call falls under, so
        the grant covers neither another rule, a replaced policy or rule
        nor a later conversation. None when the call cannot be approved for
        the chat: no scope, its rule lacks ``allow_for_chat``, its ``when``
        failed or ``grantable`` does not accept the tool ``tool_def``.
        """
        rule, clean = self._first(tool_name, args)
        return None if rule is None else self._grant_key(rule, clean, tool_name, scope, tool_def)

    def _grant_key(self, rule: ApprovalRule, clean: bool, tool_name: str, scope: str | None, tool_def: Any) -> str | None:
        if scope is None or not (clean and rule.allow_for_chat and rule.tool == tool_name) or self.grantable is None:
            return None
        try:
            if not bool(self.grantable(tool_name, tool_def)):
                return None
        except Exception:
            return None
        return "\x1f".join((scope, self._revision, rule._token, tool_name))

    def can_approve(self, request: ApprovalRequest, user: str | None) -> bool:
        """
        Whether ``user`` may decide ``request`` with its arguments; matches
        the ``can_approve`` hook of ``ApprovalCard`` and ``ApprovalQueue``.

        Requests no rule matches, e.g. from tools asking for approval
        themselves, can be decided by anyone.
        """
        rule = self.rule_for(request.tool_name, request.args)
        return rule is None or rule.permits(request, user)

    def can_decide(self, request: ApprovalRequest, user: str | None, args: dict[str, Any] | None = None) -> bool:
        """
        Whether ``user`` may approve ``request`` with ``args``, the final
        arguments after any edits. Both the proposed and the final
        arguments must allow the user, so editing a call cannot move it
        out of the user's reach.
        """
        if not self.can_approve(request, user):
            return False
        return args is None or self.can_approve(_with_args(request, args), user)


def _with_args(request: ApprovalRequest, args: dict[str, Any]) -> ApprovalRequest:
    return ApprovalRequest(
        tool_call_id=request.tool_call_id, tool_name=request.tool_name, args=dict(args),
        schema=request.schema, description=request.description, run_id=request.run_id,
        labels=request.labels,
    )


__all__ = ["ApprovalPolicy", "ApprovalRule"]


def _format_timeout(seconds: float) -> str:
    """An approval timeout in words, e.g. "10 minutes"."""
    if seconds < 90:
        return f"{seconds:g} seconds"
    minutes = seconds / 60
    return f"{minutes:.0f} minutes" if minutes < 90 else f"{minutes / 60:.1f} hours"
