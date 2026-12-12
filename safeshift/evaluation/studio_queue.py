"""Synthetic queue ledger, severity ranking and review event format for Studio."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import NamedTuple

from safeshift.data.validation import validate_identifier
from safeshift.evaluation.ct2_screening import HAZARD_LEVELS, NORMAL, SEVERITY_PRIORITY
from safeshift.evaluation.qwen_composite import digest, require

IVL, MINI = "internvl35", "minicpm"
UNQUERIED = "UNQUERIED_PEER"
MANDATORY = frozenset({"PEER_INVALID", "PEER_TECHNICAL_ERROR", "PURCHASED_OUTPUT_MISSING"})


STATUSES = ("SUCCESS", "INVALID", "TECHNICAL_ERROR", "NOT_ATTEMPTED", "MISSING")


@dataclass(frozen=True)
class SourceIdentity:
    """Caller-supplied public identifiers; one selected source/attempt per stream.

    Preserve effective implementation/configuration and series/attempt lineage.
    These strings are references, not verified artifacts or selection authority.
    Never supply credentials/private paths. No field participates in ranking.
    """

    model_id: str
    model_revision: str
    implementation_id: str
    configuration_id: str
    run_id: str
    series_id: str
    attempt_id: str

    def __post_init__(self):
        for field, value in asdict(self).items():
            validate_identifier(value, field)


def state(label):
    if label == NORMAL:
        return "PEER_NORMAL"
    if label in HAZARD_LEVELS:
        return "PEER_HAZARD"
    return {"INVALID": "PEER_INVALID", "TECHNICAL_ERROR": "PEER_TECHNICAL_ERROR",
            None: "PURCHASED_OUTPUT_MISSING", "NOT_ATTEMPTED": "PURCHASED_OUTPUT_MISSING"}[label]


class Observation(NamedTuple):
    case: str
    peer: str
    phase: str | None
    state: str
    label: str | None


@dataclass(frozen=True)
class Ledger:
    focal_n: int
    cap: int
    entries: tuple[Observation, ...]
    sha256: str
    by_case: MappingProxyType
    count_by_peer: MappingProxyType
    count_by_state: MappingProxyType

    @property
    def used(self):
        return self.focal_n + len(self.entries)

    def observation(self, case, peer):
        return next((o for o in self.by_case.get(case, ()) if o.peer==peer),
                    Observation(case,peer,None,UNQUERIED,None))

    def costs(self):
        return {"qwen3": self.focal_n, IVL: self.count_by_peer.get(IVL, 0),
                MINI: self.count_by_peer.get(MINI, 0), "total_used": self.used, "cap": self.cap}


def acquire(order, focal_n, cap, read_peer, *, peer=None, mode="single"):
    """Record scripted peer outcomes after accounting for each simulated call."""
    require(type(focal_n) is int and type(cap) is int and 0 <= len(order) <= focal_n <= cap
            and len(set(order)) == len(order), "invalid purchase context")
    entries, purchased = [], set()
    by_case = defaultdict(list)
    peer_counts, states = Counter(), Counter()

    def buy(case, physical, phase):
        require(focal_n + len(entries) < cap and (case, physical) not in purchased, "invalid peer debit")
        purchased.add((case, physical))
        entries.append(None)
        peer_counts[physical] += 1
        label = read_peer(physical, case)
        observation = Observation(case, physical, phase, state(label), label)
        states[observation.state] += 1
        entries[-1] = observation
        by_case[case].append(observation)
        return observation

    slots = cap - focal_n
    if mode == "single":
        require(peer in {IVL, MINI, None}, "unknown single peer")
        if peer is not None:
            for case in order[:slots]:
                buy(case, peer, "STAGE1")
    elif mode == "split":
        first_count = min(slots, len(order))
        split_at = (first_count + 1) // 2
        for i, case in enumerate(order[:first_count]):
            buy(case, IVL if i < split_at else MINI, "STAGE1")
        for i, case in enumerate(order[:max(0, slots - first_count)]):
            buy(case, MINI if i < split_at else IVL, "STAGE2")
    else:
        raise ValueError("Unknown synthetic acquisition mode")
    sealed = digest([focal_n, cap, entries])
    return Ledger(focal_n, cap, tuple(entries), sealed,
                  MappingProxyType({case: tuple(items) for case, items in by_case.items()}),
                  MappingProxyType(dict(peer_counts)), MappingProxyType(dict(states)))


@dataclass(frozen=True)
class Queue:
    selected: tuple[str, ...]
    sha256: str
    mandatory_n: int
    mandatory_selected_n: int
    flag_n: int
    flag_selected_n: int
    k_cap: int

    def workload(self):
        used = len(self.selected)
        return {"review_cap": self.k_cap, "unique_reviews_n": used, "unused_review_slots_n": self.k_cap-used,
                "capacity_status": "OVERLOAD" if self.mandatory_n > self.k_cap else "WITHIN_CAPACITY",
                "mandatory_n": self.mandatory_n, "mandatory_selected_n": self.mandatory_selected_n,
                "mandatory_backlog_n": self.mandatory_n-self.mandatory_selected_n,
                "ranked_slots_n": used-self.mandatory_selected_n,
                "acquired_hazard_flags_n": self.flag_n, "flag_overflow_n": self.flag_n-self.flag_selected_n,
                "fill_reviews_n": used-self.mandatory_selected_n-self.flag_selected_n}


def rank_review(ties, ledger, *, mandatory=False):
    force, priorities = set(), {}
    for item in ledger.entries:
        if mandatory and item.state in MANDATORY:
            force.add(item.case)
        elif item.state == "PEER_HAZARD":
            priorities[item.case] = SEVERITY_PRIORITY[item.label]
    ordered = [case for case in ties if case in force]
    ordered.extend(sorted((case for case in ties if case not in force),
                          key=lambda case: priorities.get(case, 0), reverse=True))
    return ordered, force, priorities


def seal_queue(ranked, ledger, k):
    order, force, flags = ranked
    require(type(k) is int and k >= 0, "invalid review cap")
    selected = tuple(order[:k])
    return Queue(selected, digest([ledger.sha256, k, selected]), len(force),
                 sum(i in force for i in selected), len(flags),
                 sum(i in flags for i in selected), k)


def case_hash(case, cohort_hash):
    return digest(["ct2-m1-case", cohort_hash, case])


def ct3_export(ranked, queue, ledger, *, cohort_hash, provenance, rule, source_by_case, focal_labels):
    order, force, flags = ranked
    items = []
    for position, case in enumerate(queue.selected, 1):
        peers = {}
        for peer in (IVL,MINI):
            item=ledger.observation(case,peer)
            peers[peer]={"state":item.state,"phase":item.phase,
                         "label":item.label if item.state in {"PEER_NORMAL","PEER_HAZARD"} else None}
        reason = "PURCHASED_ABSTENTION" if case in force else (
            "PURCHASED_HAZARD" if case in flags else "HASH_FILL")
        items.append({"audit_case_id": case_hash(case, cohort_hash), "rank": position, "reason": reason,
                      "focal": {"label": focal_labels[case], "source_kind": source_by_case.get(case)},
                      "peers": peers,
                      "visual_evidence_status": "UNAVAILABLE_NO_IMAGE_RIGHTS"})
    require(tuple(order[:queue.k_cap]) == queue.selected, "CT3 queue membership mismatch")
    export = {"schema": "safeshift-ct3-review-queue-v1", "policy": rule, "cohort_sha256": cohort_hash,
              "provenance": provenance, "ledger_sha256": ledger.sha256, "queue_sha256": queue.sha256,
              "model_calls": ledger.costs(), "workload": queue.workload(), "queue_items": items}
    return {**export, "export_sha256": digest(export)}


def append_review_event(export, events, payload):
    """Validate an append-only chain and return the proposed next event."""
    def halt(ok):
        require(ok, "integrity_halt")

    halt(export.get("export_sha256") == digest({k:v for k,v in export.items() if k != "export_sha256"}))
    cases = {row["audit_case_id"] for row in export["queue_items"]}
    keys = {"audit_case_id", "reviewer_code", "timestamp_utc", "policy_or_rubric_version",
            "evidence_snapshot_sha256", "reviewer_decision", "reason_code"}
    choices = {"CONFIRM_NORMAL", "ESCALATE_HAZARD_L1", "ESCALATE_HAZARD_L2", "ESCALATE_HAZARD_L3",
               "INSUFFICIENT_EVIDENCE", "DEFER_ADJUDICATION"}
    prev = None
    for position, row in enumerate((*events, payload), 1):
        fields = {k:v for k,v in row.items() if k in keys}
        halt(set(fields) == keys and all(isinstance(v,str) and v.strip() for v in fields.values())
             and fields["audit_case_id"] in cases and fields["reviewer_decision"] in choices
             and len(fields["evidence_snapshot_sha256"]) == 64
             and set(fields["evidence_snapshot_sha256"]) <= set("0123456789abcdef"))
        value = {**fields, "sequence": position, "queue_export_sha256": export["export_sha256"],
                 "prev_event_sha256": prev}
        entry = {**value, "event_sha256": digest(value)}
        if position <= len(events):
            halt(row == entry)
        else:
            halt(set(payload) == keys)
        prev = entry["event_sha256"]
    return entry
