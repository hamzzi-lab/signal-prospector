# BJS Soft Solutions lead generation

The repository is prepared for BJS Soft Solutions to discover up to 30 qualified USA-only B2B leads per UTC day. The target services are website development, mobile app development, custom software, AI and workflow automation, SEO/AEO, digital marketing, and dedicated developers.

## Qualification contract

A lead must be grounded in a stored public signal. The Excel export includes the company website, decision-maker name and title, LinkedIn profile when found, business email and email confidence, service requirement, buying-intent signal, original evidence URL, signal date, 0-100 qualification score, and the explainable qualification reason. Unknown values are exported as `n/a`.

The profile includes explicit procurement and project-intent terms such as RFP, request for proposal, solicitation, statement of work, implementation partner, website redesign, mobile app, automation, and development agency. Generic jobs, internships, staffing, and recruiting results are excluded from the ICP. The existing scoring engine still applies recency decay and explains every score.

## Run a batch manually

```bash
cd /path/to/signal-prospector
cp config/bjs_soft_solutions.env.example .env
./scripts/bjs_daily.sh
```

The runner writes dated `.xlsx` and `.csv` files to `data/bjs_daily/`. It uses `--no-draft`, so it does not prepare or send outreach. The repository's global safety behavior also keeps all external sends disabled unless separately configured and approved.

## Infrastructure state

The Google News RSS fallback works without credentials. Broader daily coverage requires a reachable SearXNG endpoint, configured with `SCRAPEKIT_SEARXNG_URL` or `SEARXNG_BASE`. DeepSeek is optional and improves extraction quality when `DEEPSEEK_API_KEY` is configured. The runner does not invent missing companies, people, emails, or evidence.

Daily scheduling is intentionally not installed or enabled. After the owner reviews the tested output and approves recurring execution, schedule this script on a persistent host with a lock and log policy. Do not schedule it from an ephemeral sandbox.
