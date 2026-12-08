
"""jobhunt CLI: profile -> fetch -> prefilter -> screen -> draft -> digest -> mail.

The agent never submits an application. It finds, filters, ranks and drafts.
A human reads the digest, edits the note, and presses submit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

from . import digest as digest_mod
from . import llm, mailer
from .fetch import fetch_all
from .mock import fetch_all_mock
from .prefilter import prefilter
from .providers import LLMError, resolve
from .store import Store

ROOT = Path(__file__).resolve().parent.parent


def _load_env(path: str = ".env") -> None:
    """Minimal .env reader so there is no python-dotenv dependency."""
    p = Path(path)
    if not p.exists():
        return

    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _cfg(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"config not found: {p} (run from the project root)")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def _load_profile(cfg: dict, allow_sample: bool) -> dict | None:
    path = Path(cfg.get("profile_file", "profile.json"))

    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    sample = ROOT / "profile.example.json"
    if allow_sample and sample.exists():
        print(f"  ! {path} missing — using {sample.name} for this dry run.")
        print("    Build the real one: python -m jobhunt profile --resume resume.pdf")
        return json.loads(sample.read_text(encoding="utf-8"))

    print(f"missing {path} — run `python -m jobhunt profile --resume <file>` first")
    return None


# ------------------------------------------------------------------ profile --
def cmd_profile(args) -> int:
    src = Path(args.resume)

    if not src.exists():
        print(f"resume not found: {src}")
        return 1

    is_pdf = src.suffix.lower() == ".pdf"

    try:
        provider, model = resolve("draft")
        print(f"reading {src.name} via {provider.name}/{model} ...")

        profile = llm.build_profile(
            resume_bytes=src.read_bytes() if is_pdf else None,
            resume_text=None if is_pdf else src.read_text(
                encoding="utf-8", errors="replace"
            ),
            is_pdf=is_pdf,
            provider=provider,
            model=model,
        )
    except (LLMError, ValueError) as e:
        print(f"profile extraction failed: {e}")
        return 1

    Path(args.out).write_text(
        json.dumps(profile, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"wrote {args.out}\n")
    print(json.dumps(profile, indent=2, ensure_ascii=False)[:900])
    return 0


# ---------------------------------------------------------------------- run --
def cmd_run(args) -> int:
    cfg = _cfg(args.config)
    profile = _load_profile(cfg, allow_sample=args.mock)

    if profile is None:
        return 1

    store = Store(cfg.get("seen_file", "seen.json"))
    filters = cfg.get("filters", {}) or {}

    # ---- 1. fetch
    print("\n[1/5] fetching boards")

    if args.mock:
        jobs = fetch_all_mock()
    else:
        companies = _cfg(
            cfg.get("companies_file", "companies.yaml")
        ).get("companies") or []

        if not companies:
            print("companies.yaml has no entries")
            return 1

        jobs = fetch_all(companies)

    scanned = len(jobs)

    if not scanned:
        print("no postings fetched — check the slugs in companies.yaml")
        return 1

    # ---- 2. prefilter + dedupe
    print("\n[2/5] filtering")
    jobs = prefilter(jobs, filters)
    passed_filters = len(jobs)

    jobs = store.unseen(jobs)
    print(f"  new since last run: {len(jobs)}")

    candidates = len(jobs)

    if args.limit:
        jobs = jobs[:args.limit]
        print(f"  --limit {args.limit} applied")

    # IMPORTANT:
    # Do not overwrite the previous digest when there are no new jobs.
    if not jobs:
        print("\nNo new jobs found today.")
        print("Previous digest has been preserved.")
        return 0

    # ---- 3. screen
    scorer = "keyword" if args.scorer == "keyword" else "llm"

    if scorer == "keyword":
        print(
            f"\n[3/5] screening {len(jobs)} jobs "
            "(keyword stub — DEV ONLY)"
        )
        llm.keyword_screen(jobs, profile)

    else:
        try:
            provider, model = resolve("screen")
        except LLMError as e:
            print(
                f"\n{e}\n"
                "No key? Run with --scorer keyword for an offline dry run."
            )
            return 1

        print(f"\n[3/5] screening {len(jobs)} jobs via {provider.name}/{model}")

        llm.screen(
            jobs,
            profile,
            batch_size=int(cfg.get("screen_batch_size", 8)),
            jd_chars=int(cfg.get("screen_jd_chars", 1400)),
            provider=provider,
            model=model,
            salary_preferences=cfg.get("salary_preferences"),
        )

    # If every batch failed, do not record these jobs as seen.
    if scorer == "llm" and not any(j.score is not None for j in jobs):
        print(
            "\n! screening scored nothing: every batch failed.\n"
            "  Not recording these jobs, so the next run retries them.\n"
            "  Check the warnings above (bad key, rate limit, wrong model id)."
        )
        return 1

    threshold = float(cfg.get("score_threshold", 7.0))
    top_n = int(cfg.get("max_per_digest", 5))

    shortlist = sorted(
        [j for j in jobs if (j.score or 0) >= threshold],
        key=lambda j: j.score or 0,
        reverse=True,
    )[:top_n]

    print(f"  {len(shortlist)} scored >= {threshold}")

    # ---- 4. draft
    print(f"\n[4/5] drafting kits for {len(shortlist)}")

    if not shortlist:
        print("  nothing cleared the threshold")

    elif scorer == "keyword" or args.no_draft:
        print("  skipped (keyword scorer / --no-draft)")

    else:
        try:
            provider, model = resolve("draft")
            print(f"  via {provider.name}/{model}")

            llm.draft(
                shortlist,
                profile,
                jd_chars=int(cfg.get("draft_jd_chars", 6000)),
                provider=provider,
                model=model,
            )
        except LLMError as e:
            print(f"  ! drafting unavailable: {e}")

    # ---- 5. digest
    print("\n[5/5] digest")

    digest_path = Path(cfg.get("digest_file", "out/digest.html"))
    has_saved_cards = (
        digest_path.exists()
        and "Open &amp; apply" in digest_path.read_text(encoding="utf-8")
    )

    sent = False
    subject = "(no new matches)"

    if not shortlist and has_saved_cards:
        print(f"  no jobs cleared threshold; preserved previous {digest_path}")
        if args.send:
            print("  email skipped (no jobs cleared threshold)")
    else:
        subject, doc = digest_mod.build(
            shortlist,
            scanned,
            candidates,
            store.stats(),
        )

        path = digest_mod.write(doc, digest_path)
        print(f"  wrote {path}")

        if args.send and shortlist:
            try:
                mailer.send(subject, doc)
                sent = True
            except Exception as e:
                print(
                    f"  ! email failed ({type(e).__name__}: {e}) "
                    "— digest still on disk"
                )
        elif args.send:
            print("  email skipped (no jobs cleared threshold)")
        else:
            print("  --send not passed, email skipped")

    # Record shortlisted jobs with emailed=sent, and record remaining screened
    # jobs as emailed=False so low-scoring postings are not re-screened.
    store.record(shortlist, emailed=sent)
    store.record(jobs, emailed=False)

    csv_path = store.export_csv(
        cfg.get("tracker_csv", "out/tracker.csv")
    )

    print(
        f"\nfunnel: {scanned} scanned -> {passed_filters} passed filters "
        f"-> {candidates} new -> {len(shortlist)} in digest"
    )
    print(f"subject: {subject}")
    print(f"tracker: {store.stats()} ({csv_path})")

    return 0


# --------------------------------------------------------------- send digest --
def cmd_send_digest(args) -> int:
    """Send an already-generated digest without running the job pipeline."""
    cfg = _cfg(args.config)
    digest_path = Path(cfg.get("digest_file", "out/digest.html"))

    if not digest_path.exists():
        print(f"Digest not found: {digest_path}")
        return 1

    html_doc = digest_path.read_text(encoding="utf-8")

    # Avoid emailing an empty digest.
    if "Open &amp; apply" not in html_doc:
        print("No job cards found in digest. Email not sent.")
        return 1

    subject = "Your saved job digest"

    try:
        mailer.send(subject, html_doc)
        print("Digest email sent successfully!")
        return 0

    except Exception as e:
        print(f"Email failed ({type(e).__name__}: {e})")
        return 1


# ------------------------------------------------------------------- misc --
def cmd_applied(args) -> int:
    store = Store(_cfg(args.config).get("seen_file", "seen.json"))
    ok = store.mark_applied(args.job_id)

    print("marked applied" if ok else f"unknown job_id: {args.job_id}")
    return 0 if ok else 1


def cmd_stats(args) -> int:
    cfg = _cfg(args.config)
    store = Store(cfg.get("seen_file", "seen.json"))

    print(json.dumps(store.stats(), indent=2))
    print(f"csv: {store.export_csv(cfg.get('tracker_csv', 'out/tracker.csv'))}")

    return 0


# ---------------------------------------------------------------------- main --
def main(argv=None) -> int:
    _load_env()

    p = argparse.ArgumentParser(
        prog="jobhunt",
        description="Personal job-search agent. Finds and drafts; never submits.",
    )

    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("profile", help="turn a resume into profile.json")
    sp.add_argument("--resume", required=True, help="path to a .pdf, .txt or .md resume")
    sp.add_argument("--out", default="profile.json")
    sp.set_defaults(func=cmd_profile)

    sr = sub.add_parser("run", help="run the daily pipeline")
    sr.add_argument("--mock", action="store_true", help="bundled fixtures, no network")
    sr.add_argument(
        "--scorer",
        choices=["llm", "keyword", "claude"],
        default="llm",
        help="keyword = offline stub, needs no API key ('claude' is an alias for 'llm')",
    )
    sr.add_argument("--no-draft", action="store_true", help="skip the expensive stage")
    sr.add_argument("--send", action="store_true", help="actually email the digest")
    sr.add_argument("--limit", type=int, help="cap jobs sent to the LLM (cost guard)")
    sr.set_defaults(func=cmd_run)

    sd = sub.add_parser(
        "send-digest",
        help="send the previously generated job digest",
    )
    sd.set_defaults(func=cmd_send_digest)

    sa = sub.add_parser("applied", help="mark a job_id as applied")
    sa.add_argument("job_id")
    sa.set_defaults(func=cmd_applied)

    ss = sub.add_parser("stats", help="tracker summary + CSV export")
    ss.set_defaults(func=cmd_stats)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
