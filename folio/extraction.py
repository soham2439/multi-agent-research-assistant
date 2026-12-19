"""Structured model extraction, independent citation verification and audit."""

import logging
import os
import re
from functools import lru_cache

from pydantic import ValidationError

from .models import Benchmark, Claim, Paper, Results
from .search import terms

logger = logging.getLogger(__name__)
SYSTEM = (
    "Extract benchmark results as JSON with a results array. Each item must contain model, "
    "dataset, metric, value (number), and quote (exact supporting text). Return an empty array if unsupported."
)

# Only these tightly specified sentence forms are auto-approved. Less structured
# prose remains visible, with a source link, for a reader to inspect.
ROW = re.compile(
    r"(?P<model>[\w/+.-]+(?: \d+B)?) (?:scored|achieve[sd]?|obtain(?:s|ed)?|reach(?:es|ed)?) "
    r"(?P<value>\d+(?:\.\d+)?)(?P<percent>%?) "
    r"(?P<metric>[\w%()/-]+(?: [\w%()/-]+){0,4}) on (?:the )?"
    r"(?P<dataset>[\w/-]+(?:[ .][\w/-]+){0,6})\."
)
METRIC = r"(?:top-[15] accuracy|accuracy|error|BLEU|F1(?:[- ]score)?|mAP|AP|WER|recall|precision|exact match)"
KNOWN_METRIC = re.compile(rf"(?:Test )?(?:{METRIC}|(?:relative )?score)(?: \(%\))?", re.I)
VALUE = r"(?P<value>\d+(?:\.\d+)?)(?P<percent>%?)"
DATASET_FIRST = re.compile(
    rf"On (?P<dataset>[\w/-]+(?:[ .][\w/-]+){{0,6}}), (?P<model>[\w/+.-]+) "
    rf"(?:achieved|scored|reached|obtained) {VALUE} (?P<metric>{METRIC})\."
)
FORMS = [
    re.compile(
        rf"{VALUE}\s+(?P<metric>{METRIC})\s+on (?:the )?(?P<dataset>[A-Za-z0-9_\-/]+)", re.I
    ),
    re.compile(
        rf"(?P<metric>{METRIC})\s+of\s+{VALUE}\s+on (?:the )?(?P<dataset>[A-Za-z0-9_\-/]+)", re.I
    ),
    re.compile(
        rf"on (?:the )?(?P<dataset>[A-Za-z0-9_\-/]+)[^.\n]{{0,60}}?(?P<metric>{METRIC}) (?:of |to )?{VALUE}",
        re.I,
    ),
]


def row_result(
    match: re.Match, *, model: str | None = None, quote: str | None = None
) -> Benchmark | None:
    metric = match["metric"] + (" (%)" if match["percent"] else "")
    try:
        return Benchmark(
            model=model or match["model"],
            dataset=match["dataset"],
            metric=metric,
            value=float(match["value"]),
            quote=quote or match[0],
        )
    except ValidationError:
        # A malformed or oversized row in one abstract must not discard other evidence.
        return None


def rule_results(paper: Paper) -> list[Benchmark]:
    found = []
    for line in paper.abstract.splitlines():
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            direct = ROW.fullmatch(sentence) or DATASET_FIRST.fullmatch(sentence)
            if direct:
                if row := row_result(direct):
                    found.append(row)
                continue
            for form in FORMS:
                match = form.search(sentence)
                if match and len(sentence) <= 1000:
                    title = sentence if ":" in sentence[:60] else paper.title
                    model = title.split(":")[0].strip()[:100] or "Unspecified"
                    if row := row_result(match, model=model, quote=sentence):
                        found.append(row)
                    break
    return found[:20]


@lru_cache(maxsize=1)
def extractor(endpoint: str, model_name: str):
    from pydantic_ai import Agent, NativeOutput
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.profiles.openai import OpenAIModelProfile
    from pydantic_ai.providers.openai import OpenAIProvider

    provider = OpenAIProvider(base_url=endpoint, api_key=os.getenv("FOLIO_MODEL_KEY", "local"))
    model = OpenAIChatModel(
        model_name, provider=provider, profile=OpenAIModelProfile(supports_json_schema_output=True)
    )
    return Agent(
        model,
        output_type=NativeOutput(Results),
        system_prompt=SYSTEM,
        model_settings={"temperature": 0, "timeout": 90, "max_tokens": 1200},
        retries=1,
    )


async def extract(paper: Paper) -> tuple[list[Benchmark], str]:
    endpoint = os.getenv("FOLIO_MODEL_URL")
    if not endpoint:
        return rule_results(paper), "Local parser"
    try:
        agent = extractor(endpoint, os.getenv("FOLIO_MODEL", "benchmark-extractor"))
        output = await agent.run(paper.abstract[:6000])
        proposals = output.output.results
        mode = "Pydantic AI"
        # A small adapter can abstain on dense passages. Retry at most three
        # individual sentences, keeping the original paper as the verifier's source.
        if not proposals:
            passages = [
                sentence
                for sentence in re.split(r"(?<=[.!?])\s+", paper.abstract[:6000])
                if re.search(r"\d", sentence) and re.search(rf"\b{METRIC}\b", sentence, re.I)
            ]
            if len(passages) > 1:
                mode += " · sentence retry"
                for sentence in passages[:3]:
                    message = await agent.run(sentence)
                    proposals.extend(message.output.results[:1])
        # Keep supported rows even when a small model omits part of a table.
        # Leave inconsistent proposals in the review queue for inspection.
        missed = [
            row
            for row in rule_results(paper)
            if row not in proposals and verify(row, paper).status == "supported"
        ]
        if missed:
            return [*proposals, *missed], mode + " + local parser"
        return proposals, mode
    except Exception as error:
        # Do not expose model-server details or untrusted payloads in the UI.
        logger.warning("Model unavailable (%s), using parser", type(error).__name__)
        return rule_results(paper), "Model unavailable; local parser"


def verify(result: Benchmark, paper: Paper) -> Claim:
    reason = "The supplied excerpt is absent from this source."
    status = "needs_review"
    if result.quote in paper.abstract:
        direct = ROW.fullmatch(result.quote) or DATASET_FIRST.fullmatch(result.quote)
        if not direct:
            reason = "Check the model, dataset, metric and value together in the linked paper."
        elif row_result(direct) != result:
            reason = "The proposed benchmark differs from the result in the excerpt."
        elif not any(
            result.quote == s
            for line in paper.abstract.splitlines()
            for s in re.split(r"(?<=[.!?])\s+", line)
        ):
            reason = "Only part of the source sentence was supplied."
        elif result.model.lower() in {"it", "this", "ours", "model", "method", "we", "that"}:
            reason = "The model identity is ambiguous."
        elif not KNOWN_METRIC.fullmatch(result.metric):
            reason = "Check whether this phrase names a benchmark metric."
        elif result.value > 100 and not result.metric.lower().startswith(("wer", "relative ")):
            reason = "The reported value exceeds the usual scale. Check the metric and units."
        else:
            status = "supported"
            reason = "Model, dataset, metric and value match the complete source sentence."
    return Claim(**result.model_dump(), paper_id=paper.id, status=status, reason=reason)


def _identifiers(text: str) -> set[str]:
    """Keep variant suffixes, metric names and version numbers together."""
    text = re.sub(r"\bf1-score\b", "f1", text.lower())
    return {
        name.replace("-", "")
        for name in re.findall(r"\b(?:[a-z][a-z0-9]*(?:[-./][a-z0-9]+)*|\d+[bmk])\b", text)
        if any(char.isdigit() for char in name)
    }


def relevant(candidates: list[Claim], query: str) -> list[Claim]:
    """Filter on explicit model, dataset and metric mentions independently."""
    tokens = set(terms(query))
    requested = _identifiers(query)
    matched = set()
    keep = set(range(len(candidates)))
    for key in ("model", "dataset", "metric"):
        identifiers = [_identifiers(getattr(c, key)) & requested for c in candidates]
        if any(identifiers):
            matched.update(*identifiers)
            keep.intersection_update(i for i, ids in enumerate(identifiers) if ids)
        fields = [set(terms(getattr(c, key))) for c in candidates]
        words = set().union(*fields) & tokens
        # Don't select an unrelated model solely on a shared size suffix.
        if not any(w.isalpha() or w[:1].isalpha() for w in words):
            continue
        shared = [len(words & f) for f in fields]
        keep.intersection_update(
            i
            for i, (f, n) in enumerate(zip(fields, shared))
            if n == max(shared)
            or any(
                w.isalpha() and w in f and sum(w in other for other in fields) == 1 for w in words
            )
        )
    # A shared family name or a single digit cannot prove the requested variant exists.
    if requested - matched:
        return []
    return [c for i, c in enumerate(candidates) if i in keep]


def summary(claims: list[Claim], papers: list[Paper]) -> str:
    approved = [c for c in claims if c.status in {"supported", "accepted"}]
    pending = sum(c.status == "needs_review" for c in claims)
    if not papers:
        return "No matching papers found. Try a model name, a dataset or a different source."
    if not approved:
        result = "No verified benchmark result was found in the retrieved evidence."
    else:
        refs = {p.id: i + 1 for i, p in enumerate(papers)}
        groups = {}
        for c in approved[:6]:
            unit = "%" if c.metric.endswith(" (%)") else ""
            label = f"{c.dataset} {c.metric.removesuffix(' (%)')}"
            groups.setdefault(label, []).append(
                f"{c.value:g}{unit} for {c.model} [{refs[c.paper_id]}]"
            )
        result = " ".join(f"{label} was {', '.join(values)}." for label, values in groups.items())
        if len(approved) > 6:
            result += f" See the evidence for {len(approved) - 6} more results."
    if pending:
        result += (
            f" {pending} proposed {'result needs' if pending == 1 else 'results need'} review."
        )
    return result


def audit(run_id: str, claims: list[Claim]):
    if not (os.getenv("LANGFUSE_SECRET_KEY") and os.getenv("LANGFUSE_PUBLIC_KEY")):
        return
    try:
        from langfuse import get_client

        client = get_client()
        with client.start_as_current_observation(
            name="citation-checks", as_type="span", metadata={"run": run_id}
        ) as span:
            for claim in claims:
                span.score(
                    name="citation-supported",
                    value=float(claim.status == "supported"),
                    comment=f"{claim.paper_id} {claim.id} {claim.reason}",
                )
    except Exception:
        logger.warning("Langfuse unavailable; checks are persisted with the run")
