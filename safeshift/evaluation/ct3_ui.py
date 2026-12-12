"""Adapt the sealed CT3-M1 metadata audit to live and offline interfaces."""

from hashlib import sha256
import json
from pathlib import Path
import secrets
from tempfile import mkdtemp
from threading import RLock

from safeshift.evaluation import studio_queue
from safeshift.evaluation import ct3_audit as audit
from safeshift.evaluation.ct3_ui_assets import render_html
from safeshift.evaluation.qwen_composite import digest
from safeshift.evaluation.studio_queue import SourceIdentity

LIVE = "LOOPBACK_LIVE"
OFFLINE = "STATIC_SNAPSHOT_OFFLINE"
DEMO = "SYNTHETIC_DEMO"
PRESETS = ("v11", "overload", "v1")
DECISIONS = (
    "CONFIRM_NORMAL", "ESCALATE_HAZARD_L1", "ESCALATE_HAZARD_L2",
    "ESCALATE_HAZARD_L3", "INSUFFICIENT_EVIDENCE", "DEFER_ADJUDICATION",
)
REVIEW_FIELDS = frozenset({
    "audit_case_id", "reviewer_code", "policy_or_rubric_version",
    "reviewer_decision", "reason_code", "timestamp_utc",
})
SIDE_CAR = "APP_GENERATED_LOCAL_SIDECAR"
PERSISTED_ERROR = "REVIEW_APPENDED_HEAD_RECEIPT_WRITE_FAILED"
HEAD_WARNINGS = {
    "NO_REVIEW_LOG": "Chưa cấu hình nhật ký duyệt cho nguồn này. Không có chuỗi sự kiện để đối chiếu.",
    "NONE": "Chuỗi hash nội bộ cần biên nhận lưu độc lập để phát hiện việc xóa trọn phần đuôi.",
    SIDE_CAR: "Sidecar do ứng dụng sinh cùng log. Custodian cần bảo quản một bản độc lập "
              "ngoài quyền sửa của bên giữ log.",
}


def build_preset(kind="v11"):
    """Reproduce the immutable CT3-M1 synthetic fixture inputs in production."""
    cases = {"v1": ("synthetic-minimal",), "v11": ("alpha", "beta", "gamma", "delta"),
             "overload": ("synthetic-overload-1", "synthetic-overload-2")}[kind]
    overload = kind == "overload"
    observations = {
        ("alpha", studio_queue.IVL): "Level01", ("alpha", studio_queue.MINI): "INVALID",
        ("beta", studio_queue.IVL): "Level04", ("beta", studio_queue.MINI): None,
        ("gamma", studio_queue.MINI): "TECHNICAL_ERROR", ("delta", studio_queue.MINI): "Level04",
    }
    ledger = studio_queue.acquire(
        cases, len(cases), {"v1": 1, "v11": 10, "overload": 4}[kind],
        lambda peer, case: observations.get((case, peer), "INVALID"),
        peer=studio_queue.IVL if overload else None, mode="split" if kind == "v11" else "single",
    )
    ranked = studio_queue.rank_review(cases, ledger, mandatory=overload)
    queue = studio_queue.seal_queue(ranked, ledger, 1 if overload else len(cases))
    identity = SourceIdentity(
        "synthetic/MiniCPM", "fixture-revision", "fixture-implementation",
        digest("fixture-config"), "fixture-run", "fixture-series", "fixture-attempt",
    )
    artifact = digest("fixture-artifact")
    original = audit.execution_lineage(
        identity, status="INVALID", label="INVALID", artifact_sha256=artifact,
        original_strict_c1_label="INVALID",
    )
    product_fields = ("model_id", "revision", "config_sha256", "artifact_sha256")
    provenance = {"products": {studio_queue.MINI: {"synthetic": {
        key: original[key] for key in product_fields
    }}}}
    base = studio_queue.ct3_export(
        ranked, queue, ledger, cohort_hash=digest(["synthetic-ct3", list(cases)]),
        provenance=provenance,
        rule="synthetic_severity_priority",
        source_by_case=dict.fromkeys(cases, "SYNTHETIC"),
        focal_labels=dict.fromkeys(cases, "Level04"),
    )
    if kind == "v11":
        ids = [row["audit_case_id"] for row in base["queue_items"]]
        base = audit.build_ct3_v11_export(
            base_export=base,
            op_case_keys={case: f"{i:032x}" for i, case in enumerate(ids, 1)},
            lineage_by_case={ids[0]: {
                "original_execution": original,
                "cpu_derived": {"derivation_id": "Normalization-V1",
                                "decision_ref": "SYNTHETIC-DECISION",
                                "source_seal_sha256": artifact, "derived_label": "Level04"},
            }},
        )
    return base


def build_halt_viewmodel(error, runtime_mode=OFFLINE):
    return {
        "status": error.status, "error_code": error.code, "evidence_state": "conflict",
        "runtime_mode": runtime_mode, "cases": [], "allow_write": False, "allow_export": False,
    }


def build_viewmodel(report, queue, *, file_sha256, data_mode, runtime_mode,
                    head=None, head_origin="NONE", allow_write=False):
    """Build UI-only summaries from the verified, role-filtered audit report."""
    cases = report["cases"]
    events = sorted((event for case in cases for event in case["human_reviewer_decisions"]),
                    key=lambda event: event["sequence"])
    warning_key = "NO_REVIEW_LOG" if report["chain_head_anchoring"] == "NO_REVIEW_LOG" else head_origin
    return {
        **report, "runtime_mode": runtime_mode, "data_mode": data_mode,
        "allow_write": allow_write and data_mode == DEMO and runtime_mode == LIVE,
        "allow_export": runtime_mode == LIVE,
        "file_sha256": file_sha256, "products_sha256": report["provenance"]["products_sha256"],
        "model_calls": queue["model_calls"], "workload": queue["workload"],
        "reviewed_cases_n": sum(bool(case["human_reviewer_decisions"]) for case in cases),
        "review_events": events, "review_choices": DECISIONS,
        "reasons": audit.REASONS,
        "trusted_head": head, "head_receipt_origin": head_origin,
        "head_receipt_warning": HEAD_WARNINGS[warning_key],
    }


def _json(value):
    return audit.canonical_bytes(value) + b"\n"


def _fresh_directory(path):
    path = audit.output_path(path)
    try:
        path.mkdir()
    except FileExistsError:
        raise audit.AuditError("OUTPUT_ALREADY_EXISTS") from None
    return path


class CT3UISession:
    """Keep a single queue and receipt history for one local session."""

    def __init__(self, *, preset="v11", readonly=False, runtime_mode=LIVE):
        if preset not in PRESETS:
            raise audit.AuditError("INVALID_QUEUE_SOURCE")
        self._preset = build_preset(preset)
        self._readonly = readonly
        self._review_log = None
        self.runtime_mode = runtime_mode

        self._head = None
        self._head_origin = "NONE"
        self._seen_log = False
        self._halt = None
        self._session_dir = None
        self._lock = RLock()

    def _load_log(self):
        if self._review_log is None:
            return None
        if self._review_log.exists() or self._review_log.is_symlink():
            self._seen_log = True
            return audit.read_review_log(self._review_log)
        if self._seen_log:
            raise audit.AuditError("LOG_TAIL_DELETED_OR_HEAD_MISMATCH")
        if (self._head is not None or self._readonly
                or self.runtime_mode == OFFLINE):
            return audit.read_review_log(self._review_log)
        return ()

    def _verified(self):
        if self._halt is not None:
            raise self._halt
        queue = self._preset
        file_sha = sha256(_json(queue)).hexdigest()
        audit.EvidenceIntegrityGate().verify(queue, file_sha256=file_sha)
        allow_write = self.runtime_mode == LIVE and not self._readonly
        events = self._load_log()
        report = audit.audit_report(queue, events=events, trusted_head=self._head)
        model = build_viewmodel(report, queue, file_sha256=file_sha, data_mode=DEMO,
                                runtime_mode=self.runtime_mode, head=self._head,
                                head_origin=self._head_origin, allow_write=allow_write)
        return queue, model

    def verify(self):
        with self._lock:
            try:
                return self._verified()[1]
            except OSError:
                raise audit.AuditError("LOCAL_IO_ERROR") from None

    def state(self):
        try:
            return self.verify()
        except audit.AuditError as error:
            return build_halt_viewmodel(error, self.runtime_mode)

    def _workspace(self):
        if self._session_dir is None:
            self._session_dir = Path(mkdtemp(prefix="safeshift-studio-")).resolve()
        return self._session_dir

    def prepare_live(self):
        """Set up a fresh synthetic workspace after validation, without creating a log."""
        with self._lock:
            state = self.state()
            if state["status"] != "VERIFIED":
                return
            if state["allow_write"] and self._review_log is None:
                self._review_log = self._workspace() / "review.jsonl"

    @property
    def session_directory(self):
        return self._session_dir

    def append_decision(self, payload):
        with self._lock:
            queue, model = self._verified()
            if not model["allow_write"]:
                raise audit.AuditError("REVIEW_WRITE_DISABLED", status="ACCESS_DENIED")
            if self._review_log is None:
                self._review_log = self._workspace() / "review.jsonl"
            log = audit.AppendOnlyReviewLog(self._review_log, queue)
            directory = log.path.parent
            sequence = model["review_events_n"] + 1
            receipt = audit.output_path(Path(directory) / f"{log.path.name}.head.{sequence}.json")
            try:
                # Match the verified prefix again under the M1 writer lock. This temporary
                # comparison is session state, never an independently held receipt.
                prior = self._head or audit.TrustedLogHead._create(queue, model["review_events"])
                event = log.append(payload, trusted_head=prior, head_receipt_out=receipt)
            except audit.AuditError as error:
                if error.code == PERSISTED_ERROR:
                    self._halt = error
                raise
            except OSError:
                self._halt = audit.AuditError("REVIEW_WRITE_OUTCOME_UNCERTAIN")
                raise self._halt from None
            try:
                head = audit.read_json(receipt, "LOG_TAIL_DELETED_OR_HEAD_MISMATCH")
                audit.verify_review_event_chain(audit.read_review_log(log.path), queue,
                                                trusted_head=head)
            except (audit.AuditError, OSError):
                self._halt = audit.AuditError("REVIEW_APPENDED_HEAD_RECEIPT_VERIFICATION_FAILED")
                raise self._halt from None
            self._head = head
            self._head_origin = SIDE_CAR
            self._seen_log = True
            return event

    def export(self, *, output=None, output_dir=None):
        with self._lock:
            return export_bundle(self.verify(), output=output, output_dir=output_dir)

    def export_live(self):
        with self._lock:
            model = self.verify()
            root = self._workspace()
            destination = audit.output_path(Path(root) / ("bundle-" + secrets.token_hex(8)))
            destination.parent.mkdir(parents=True, exist_ok=True)
            export_bundle(model, output_dir=destination)
            return destination.name


def _offline(model):
    return {**model, "runtime_mode": OFFLINE, "allow_write": False, "allow_export": False}


def export_bundle(model, *, output=None, output_dir=None):
    """Export a self-contained snapshot and, optionally, its accompanying audit files."""
    snapshot = _offline(model)
    html = render_html(snapshot).encode("utf-8")
    target = audit.output_path(output) if output is not None else None
    directory = audit.output_path(output_dir) if output_dir is not None else None
    if target is not None and (target.exists() or (directory and target.is_relative_to(directory))):
        raise audit.AuditError("OUTPUT_ALREADY_EXISTS")
    if directory is not None:
        directory = _fresh_directory(directory)
        if snapshot["status"] == "VERIFIED":
            report = _json(snapshot)
            formatted = json.dumps(snapshot, ensure_ascii=False, sort_keys=True,
                                   indent=2, allow_nan=False)
            markdown = "# SafeShift CT3-M2\n\n" + "".join(
                f"    {line}\n" for line in formatted.split("\n")
            )
            verify = {key: snapshot[key] for key in (
                "status", "file_sha256", "export_sha256", "cohort_sha256", "ledger_sha256",
                "queue_sha256", "products_sha256", "verified_cases_n", "chain_head_anchoring",
                "head_receipt_origin", "trusted_head", "access_control_scope",
            )}
            audit.write_fresh(directory / "report.json", report)
            audit.write_fresh(directory / "report.md", markdown.encode("utf-8"))
            audit.write_fresh(directory / "verify.json", _json(verify))
        audit.write_fresh(directory / "ui_bundle.html", html)
    if target is not None:
        audit.write_fresh(target, html)
    return html
