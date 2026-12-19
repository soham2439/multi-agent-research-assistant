"""Structured model extraction, independent citation verification and audit."""

import logging
import os
import re
from functools import lru_cache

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
    r"(?P<model>[\w/+.-]+(?: \d+B)?) (?:scored|achieves?|obtains?|reaches?) "
    r"(?P<value>\d+(?:\.\d+)?)(?P<percent>%?) "
    r"(?P<metric>[\w%()/-]+(?: [\w%()/-]+){0,4}) on (?:the )?"
    r"(?P<dataset>[\w/-]+(?:[ .][\w/-]+){0,6})\."
)
METRIC = r"(?:top-[15] accuracy|accuracy|error|BLEU|F1(?: score)?|mAP|AP|WER|recall|precision|exact match)"
VALUE = r"(?P<value>\d+(?:\.\d+)?)(?P<percent>%?)"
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


def row_result(match: re.Match) -> Benchmark:
    metric = match["metric"] + (" (%)" if match["percent"] else "")
    return Benchmark(
        model=match["model"],
        dataset=match["dataset"],
        metric=metric,
        value=float(match["value"]),
        quote=match[0],
    )


def rule_results(paper: Paper) -> list[Benchmark]:
    found = []
    for line in paper.abstract.splitlines():
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            direct = ROW.fullmatch(sentence)
            if direct:
                found.append(row_result(direct))
                continue
            for form in FORMS:
                match = form.search(sentence)
                if match and len(sentence) <= 1000:
                    title = sentence if ":" in sentence[:60] else paper.title
                    model = title.split(":")[0].strip()[:100] or "Unspecified"
                    found.append(
                        Benchmark(
                            model=model,
                            dataset=match["dataset"],
                            metric=match["metric"] + (" (%)" if match["percent"] else ""),
                            value=float(match["value"]),
                            quote=sentence,
                        )
                    )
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
        return output.output.results, "Pydantic AI"
    except Exception as error:
        # Do not expose model-server details or untrusted payloads in the UI.
        logger.warning("Model unavailable (%s), using parser", type(error).__name__)
        return rule_results(paper), "Model unavailable; local parser"


def verify(result: Benchmark, paper: Paper) -> Claim:
    reason = "The supplied excerpt is absent from this source."
    status = "needs_review"
    if result.quote in paper.abstract:
        direct = ROW.fullmatch(result.quote)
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
        else:
            status = "supported"
            reason = "Model, dataset, metric and value match the complete source sentence."
    return Claim(**result.model_dump(), paper_id=paper.id, status=status, reason=reason)


def relevant(candidates: list[Claim], query: str) -> list[Claim]:
    """Filter on explicit model, dataset and metric mentions independently."""
    tokens = set(terms(query))
    keep = set(range(len(candidates)))
    for key in ("model", "dataset", "metric"):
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
