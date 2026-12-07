"""HTML for the dashboard. Every value from the database is escaped: topics, scripts,
feedback and errors come from users and from the LLM, so they must never be treated as HTML."""

from collections.abc import Sequence
from html import escape

from shortsforge.dashboard.stats import RunStats
from shortsforge.pipeline.models import RunRecord

STYLE = """
body { font-family: -apple-system, system-ui, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; color: #1f2328; }
h1 { margin-bottom: .2rem; } a { color: #0969da; text-decoration: none; } a:hover { text-decoration: underline; }
.muted { color: #656d76; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .75rem; margin: 1.5rem 0; }
.card { border: 1px solid #d0d7de; border-radius: 8px; padding: .75rem 1rem; }
.card .value { font-size: 1.5rem; font-weight: 600; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: .5rem; border-bottom: 1px solid #d0d7de; vertical-align: top; }
th { font-size: .85rem; color: #656d76; } td.num { text-align: right; font-variant-numeric: tabular-nums; }
.badge { padding: .1rem .5rem; border-radius: 1rem; font-size: .8rem; font-weight: 600; }
.completed { background: #dafbe1; color: #1a7f37; } .rejected { background: #fff8c5; color: #9a6700; }
.failed { background: #ffebe9; color: #cf222e; }
.detail { display: grid; grid-template-columns: 1fr 340px; gap: 2rem; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: .4rem 1rem; } dt { color: #656d76; }
pre { white-space: pre-wrap; background: #f6f8fa; padding: 1rem; border-radius: 8px; }
video { width: 100%; border-radius: 8px; background: #000; }
@media (max-width: 760px) { .detail { grid-template-columns: 1fr; } }
"""


def _page(title: str, body: str) -> str:
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{escape(title)}</title><style>{STYLE}</style></head><body>{body}</body></html>"
    )


def _badge(status: str) -> str:
    return f"<span class='badge {escape(status)}'>{escape(status)}</span>"


def _or_dash(value: object, fmt: str = "{}") -> str:
    return "-" if value is None else escape(fmt.format(value))


def _card(label: str, value: str) -> str:
    return f"<div class='card'><div class='muted'>{escape(label)}</div><div class='value'>{value}</div></div>"


def index_page(records: Sequence[RunRecord], stats: RunStats) -> str:
    cards = "".join(
        [
            _card("Runs", str(stats.runs)),
            _card("Completed / rejected / failed", f"{stats.completed} / {stats.rejected} / {stats.failed}"),
            _card("Approval rate", _or_dash(None if stats.approval_rate is None else stats.approval_rate * 100, "{:.0f}%")),
            _card("Average score", _or_dash(stats.average_score, "{:.1f}/10")),
            _card("Average narration", _or_dash(stats.average_audio_seconds, "{:.1f}s")),
            _card("Total LLM cost", f"${stats.total_cost_usd:.4f}"),
        ]
    )
    rows = "".join(
        f"<tr><td><a href='/runs/{r.id}'>#{r.id}</a></td><td>{r.started_at:%Y-%m-%d %H:%M}</td>"
        f"<td><a href='/runs/{r.id}'>{escape(r.topic)}</a></td><td>{_badge(r.status)}</td>"
        f"<td class='num'>{_or_dash(r.score, '{}/10')}</td><td class='num'>{_or_dash(r.rewrites)}</td>"
        f"<td class='num'>{r.input_tokens + r.output_tokens:,}</td><td class='num'>${r.cost_usd:.4f}</td>"
        f"<td class='num'>{_or_dash(r.audio_seconds, '{:.1f}s')}</td><td class='num'>{r.duration_seconds:.0f}s</td></tr>"
        for r in records
    )
    table = (
        "<table><thead><tr><th>Run</th><th>Started</th><th>Topic</th><th>Status</th><th>Score</th>"
        "<th>Rewrites</th><th>Tokens</th><th>Cost</th><th>Audio</th><th>Time</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        if records
        else "<p class='muted'>No runs yet. Make one with <code>python -m shortsforge.pipeline.run \"topic\"</code>.</p>"
    )
    body = f"<h1>ShortsForge runs</h1><p class='muted'>Every pipeline run, newest first.</p><div class='cards'>{cards}</div>{table}"
    return _page("ShortsForge runs", body)


def run_page(record: RunRecord, script_json: str | None, has_video: bool) -> str:
    facts = [
        ("Status", _badge(record.status)),
        ("Started", f"{record.started_at:%Y-%m-%d %H:%M:%S}"),
        ("Run time", f"{record.duration_seconds:.1f}s"),
        ("Title", _or_dash(record.title)),
        ("Score", _or_dash(record.score, "{}/10")),
        ("Approved", _or_dash(record.approved)),
        ("Rewrites", _or_dash(record.rewrites)),
        ("LLM calls", str(record.llm_calls)),
        ("Tokens", f"{record.input_tokens:,} in / {record.output_tokens:,} out"),
        ("Cost", f"${record.cost_usd:.6f}"),
        ("Narration", _or_dash(record.audio_seconds, "{:.1f}s")),
        ("Folder", f"<code>{escape(str(record.run_dir))}</code>"),
    ]
    details = "".join(f"<dt>{escape(k)}</dt><dd>{v}</dd>" for k, v in facts)
    sections = ""
    if record.error:
        sections += f"<h2>Error</h2><pre>{escape(record.error)}</pre>"
    if record.feedback:
        sections += f"<h2>Reviewer feedback</h2><pre>{escape(record.feedback)}</pre>"
    if script_json:
        sections += f"<h2>Script</h2><pre>{escape(script_json)}</pre>"
    video = (
        f"<video controls preload='metadata' src='/runs/{record.id}/video'></video>"
        if has_video
        else "<p class='muted'>No video for this run.</p>"
    )
    body = (
        f"<p><a href='/'>&larr; All runs</a></p><h1>Run #{record.id}: {escape(record.topic)}</h1>"
        f"<div class='detail'><div><dl>{details}</dl>{sections}</div><div>{video}</div></div>"
    )
    return _page(f"Run #{record.id}", body)
