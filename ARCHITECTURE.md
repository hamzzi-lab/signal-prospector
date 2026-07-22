# Prospector — Architecture

A free-first, self-hosted, signal-based B2B prospecting engine. It answers one
question — *"who is in buying mode right now, and what do I say to them?"* — end
to end, on free infrastructure, and is **draft-first** (it never auto-acts on a
real account).

## The pipeline

```
  ICP profile
      |
  1. DETECT      signal detectors -> buying-intent events           prospector/signals/*
      |          (funding, job_change, leadership_change, hiring,
      |           expansion, competitor_engagement, post_engagement, news)
      v
  2. SCORE       ICP fit x signal strength x recency -> 0..100       prospector/icp.py
      |          + explainable "why this lead" reason
      v
  3. ENRICH      decision-maker + best-guess email + MX validate     prospector/enrich.py
      |
      v
  4. OUTREACH    signal-aware personalized draft (email/linkedin)    prospector/outreach.py
      |          multi-language, A/B variants
      v
  5. REPLIES     classify inbound + draft a ready-to-send response   prospector/reply.py
      |
      v
  6. OPTIMIZE    weekly "what converts" -> feeds back into step 4    prospector/campaign.py
```

## Modules

| Layer | File | Role |
|------|------|------|
| Config | `prospector/config.py` | env loading, paths, tunables (single source of truth) |
| Storage | `prospector/db.py` | SQLite schema + CRUD (icp, companies, contacts, signals, leads, campaigns, messages, replies, learnings, runs) |
| LLM | `prospector/llm.py` | DeepSeek chat + json_object mode, retry/backoff (any OpenAI-compatible endpoint) |
| Search | `prospector/search.py` | free injectable `search_fn` (SearXNG, Serper fallback) |
| Scrape | `prospector/scrape.py` | free fetch cascade httpx -> headless browser -> PDF, trafilatura extract |
| Signal contract | `prospector/signals/base.py` | `Signal` dataclass, `SignalSource` protocol, `persist_signals`, per-kind weights |
| Detectors | `prospector/signals/{funding,jobchange,hiring,social,news,tech_adoption}.py` | one detector per signal family |
| Registry | `prospector/signals/registry.py` | runs all detectors with injected free functions |
| Scoring | `prospector/icp.py` | ICP model + transparent composite scorer |
| Enrichment | `prospector/enrich.py` | email waterfall + contact discovery + free MX check |
| Outreach | `prospector/outreach.py` | DeepSeek signal-aware message generation |
| Replies | `prospector/reply.py` | sentiment classification + draft replies |
| Campaign | `prospector/campaign.py` | orchestration + weekly optimization (learnings) |
| Export | `prospector/export.py` | CSV/Excel + HubSpot/Pipedrive sync |
| Notify | `prospector/notify.py` | Telegram digest of hot leads |
| Pipeline | `prospector/pipeline.py` | end-to-end orchestrator detect->score->enrich->draft |
| Web | `prospector/web/app.py` | Flask dashboard (leads, signals, drafts, replies, stats) |
| CLI | `cli.py` | the `prospector` command surface |
| MCP | `prospector/mcp_server.py` | stdio MCP server exposing the same engine to Claude |

## Design rules

- **Free-first**: SearXNG / httpx before anything paid; PDF/Firecrawl last, and only if a key is present.
- **Never fabricate**: unknown => `None` / `n/a`. Detectors skip results they cannot ground to a real company.
- **Provider-agnostic LLM**: DeepSeek by default via an OpenAI-compatible client; swappable through `DEEPSEEK_URL` / `DEEPSEEK_MODEL`. A deterministic offline fallback keeps every step working (and unit-tested) without network.
- **Draft-first**: LinkedIn is never auto-sent from a real account; email sends only when `EMAIL_AUTOSEND=1` and SMTP is configured. Default = a human reviews drafts.
- **No em/en-dashes** in any recipient-facing text (emails, replies, exports) — enforced in post-processing.
- **Idempotent**: every insert dedups on a natural key; re-runs never double rows.

## Notable design choices

- Outreach is **draft-first**, not auto-send, to respect platform ToS and keep a human in the loop.
- Enrichment is **free MX-validated pattern guessing**, not a paid multi-provider waterfall — cheaper, transparent, and honest about confidence (`verified` / `risky` / `invalid` / `guessed`).
- Signals come from **free web/social discovery**, not a private intent-data graph.
- Single-tenant, self-hosted, ~$0 marginal cost. The value loop — *right buyer + right moment + contextual message* — is what matters, and it is fully in the open here.
