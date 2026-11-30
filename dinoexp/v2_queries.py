"""Truth accessible to the evaluator only; keep reference ambiguity and scene presence separate."""


def check_query(q, candidates):
    ids = set(candidates)
    if len(ids) != len(candidates) or len(ids) not in (4, 6):
        raise ValueError("each scene needs distinct persistent candidate identities")
    present = q["reference_instance_uid"] in ids
    if q["presence_truth"] != ("present" if present else "absent"):
        raise ValueError("reference/scene identity membership contradicts presence truth")
    if q["kind"] == "target_absent" and present:
        raise ValueError("absent donor is a candidate")
    if q["kind"] == "cross_ref" and not present:
        raise ValueError("cross-domain positive must preserve the actual instance")
    if q["identifiability"] not in ("unique", "ambiguous", "pending_review"):
        raise ValueError("unknown review status")
    if q["identifiability"] == "ambiguous" and (
        not q.get("review_reason") or len(set(q.get("plausible_answers", []))) < 2
    ):
        raise ValueError("ambiguous queries need reviewed alternatives and rationale")
    if not set(q.get("plausible_answers", [])) <= ids | {"ABSENT"}:
        raise ValueError("invalid alternative")


def outcome(q, candidates, prediction):
    check_query(q, candidates)
    if prediction not in {*candidates, "INSUFFICIENT", "ABSENT"}:
        raise ValueError("invalid response")
    if q["identifiability"] == "pending_review":
        return "unscored"
    if prediction == "INSUFFICIENT":
        return "justified_abstention" if q["identifiability"] == "ambiguous" else "deferred"
    if q["identifiability"] == "ambiguous":
        return "unsupported_decision"
    if q["presence_truth"] == "absent":
        return "correct_rejection" if prediction == "ABSENT" else "false_accept"
    if prediction == "ABSENT":
        return "false_absent"
    return "correct_identity" if prediction == q["reference_instance_uid"] else "wrong_identity"
