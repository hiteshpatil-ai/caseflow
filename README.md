# CaseFlow: Tier 0/1 IT Case and Access Governance Automation for Salesforce

CaseFlow is a **team of 15 AI agents** that automates the repetitive Tier 0/1 IT and access cases that arrive in Salesforce Service Cloud,
and prepares the tricky ones so an engineer can resolve them faster. Risky actions always wait for a
human approver, and every step is written to a tamper-evident audit log.

> Built on synthetic data to show the approach. Plugging in a real org is a configuration step (see `salesforce/SETUP.md`).

## The agent team

Each agent owns one job. Agents never call each other directly: they talk through a message bus, ask each
other questions, and hand work on. Only the **Executor** may change Salesforce, and the **Audit** agent hears
every message.

```mermaid
flowchart LR
    SF[Salesforce Case] --> IN[Intake] --> TR[Triage<br/>ML + optional LLM]
    TR -->|unsure| SD[Service Desk<br/>human]
    TR --> AC[Access] & ID[Identity] & KN[Knowledge] & DG[Diagnosis] & INC[Incident]
    AC <-->|evaluate| PO[Policy]
    DG <-->|role bundles| PO
    ID <-->|kb.query| KN
    AC -->|risky| AP[Approval]
    INC --> PR[Problem]
    GV[Governance<br/>reviews, movers] --> EX
    AC & ID & KN & DG & INC & AP & SD --> EX[Executor<br/>only agent that changes Salesforce]
    EX -->|failed| MO[Monitor<br/>retry, dead letter, reconcile]
    MO --> EX
    EX --> SFAPI[(Salesforce API)]
    AU[Audit<br/>hears everything] -.- EX
```

| Agent | Job |
|---|---|
| Intake | Receives and normalises the case |
| Triage | ML classification and confidence; optional LLM second opinion (Claude/OpenAI) on unsure cases |
| Knowledge | Answers from the knowledge base with citations; answers other agents' questions |
| Policy | Eligibility, risk, approvers, duration, separation of duties |
| Access | Access requests end to end |
| Identity | Logins and leavers; asks Knowledge before replying |
| Diagnosis | Visibility cases; asks Policy for the role's bundles, prepares targeted checks |
| Incident | Priority and duplicate detection; signals Problem |
| Approval | Collects approvals from managers and access owners; blocks anyone not listed |
| Executor | The only agent that changes Salesforce: allow-list, idempotency, step limit |
| Monitor | Retries record-lock and API-limit errors with backoff, dead-letters the rest, double-checks every access change |
| Governance | Quarterly access reviews, org health, role changes |
| Problem | Clusters recurring issues and recommends what to automate or document next |
| Audit | Writes every message to the hash-chained log |
| Service Desk | Hands cases to people with the agents' notes |

**Agent team results** (`python scripts/run_agents.py`, 300 cases, **10% of Salesforce actions failing on purpose**):
50.7% closed with no human touch, 56.6% handling effort saved, 2,847 messages between agents (9.5 per case),
9 failures recovered by the Monitor, 2 unfixable ones dead-lettered to a person, 40/40 access changes
confirmed in Salesforce, intruder approval blocked, 3,560 audit entries with a valid chain.
Report: `reports/agents_report.html` (includes real agent conversation transcripts).

## Results (replay of 300 cases written in wording the model never saw)

| Metric | Result |
|---|---|
| Cases closed with no human touch (resolved or policy-declined) | **51.0%** |
| Fully auto-resolved | **34.0%** |
| Manual handling effort saved* | **57.1%** (about **109 hours per 1,000 cases**) |
| Triage accuracy on held-out wording | **93.8%** (macro-F1 0.917) |
| Accuracy on the cases it chose to automate | **95.8%**, with 10.3% sent to a person |
| Access grants created | **41**, every one with an expiry date |
| Safety checks | unauthorised approver blocked, non-allow-listed action blocked, duplicate action skipped, audit chain valid, tampering detected: **5/5** |

\*Uses assumed manual minutes per case type (in `scripts/run_demo.py`); swap in real team numbers.

### Access governance (synthetic org of 500 users)

| Metric | Result |
|---|---|
| Lines managers had to review | **149 flagged out of 877 assignments (83% fewer)**, each manager sees only their own team |
| Inactive users (90+ days or never logged in) | 70 found, **49 frozen** after manager review |
| Access not eligible for the user's role (drift) | 70 found, **down to 15** after review and role changes |
| Access revoked | **58** (11 high-risk grants revoked automatically when not reviewed by the deadline) |
| Role changes (movers) | 40 processed: **40 no-longer-eligible grants removed**, 36 new-role baseline bundles added |
| Evidence | Every decision exported to `reports/access_review_evidence.csv` and the hash-chained audit log |

Full report: `reports/report.html` · raw numbers: `reports/metrics.json`

## How it works

```mermaid
flowchart LR
    A[Case created in Service Cloud] -->|Record-triggered Flow + Apex Queueable callout| B[CaseFlow API]
    B --> C{Triage model<br/>confidence >= threshold?}
    C -- no --> H[Service desk queue<br/>human triage]
    C -- yes --> D{Category}
    D --> E1[Access agent<br/>extract + policy engine]
    D --> E2[Login agent<br/>reset or route to security]
    D --> E3[Knowledge agent<br/>hybrid retrieval with citation]
    D --> E4[Visibility agent<br/>access diagnosis for engineer]
    D --> E5[Incident agent<br/>priority + duplicate detection]
    D --> E6[Offboarding agent<br/>freeze now, deactivate after approval]
    E1 -->|low risk| G[Grant with expiry]
    E1 -->|medium/high risk| P[Approval queue<br/>manager / access owner]
    P -->|all approvers yes| G
    E1 -->|not eligible| R[Decline with reason]
    G & E2 & E3 & E4 & E5 & E6 & R --> X[Action executor<br/>allow-list, idempotency, step limit]
    X --> S[Salesforce REST API]
    X --> L[(Hash-chained audit log)]
```

| Component | File | What it does |
|---|---|---|
| Triage model | `caseflow/triage.py` | TF-IDF word + character n-grams, calibrated logistic regression. Confidence below 0.60 goes to a person; offboarding needs 0.85 and access requests 0.70, because those actions are harder to undo. |
| Knowledge retrieval | `caseflow/retrieval.py` | BM25 + TF-IDF cosine fused with Reciprocal Rank Fusion. Cites the article and abstains when evidence is weak. |
| Extraction | `caseflow/extract.py` | Deterministic: target user, permission set group (with typo-tolerant matching), duration, stated approval. |
| Policy engine | `caseflow/policy.py` + `config/access_policy.json` | Role eligibility, risk tier, approval chain, maximum duration, separation of duties. The model never decides access; the policy does. |
| Orchestrator and agents | `caseflow/orchestrator.py` | One specialist agent per case type, plus the human-in-the-loop approval queue. |
| Guardrails | `caseflow/orchestrator.py` (`ActionExecutor`) | Allow-listed actions only, idempotency keys, step limit, dry-run mode. |
| Audit log | `caseflow/audit.py` | Append-only JSONL; each entry stores the hash of the previous one, so edits are detectable. |
| Salesforce adapter | `caseflow/salesforce.py` | Mock org for the demo; live mode via REST (PermissionSetAssignment with ExpirationDate, UserLogin freeze, password reset, CaseComment, queue routing). SOQL inputs are escaped. |
| Access governance | `caseflow/governance.py` | Org health scan (inactive users, ineligible access, high-risk re-certification), manager review campaigns, deadline policy, SOX evidence export, and role-change (mover) handling. |
| API | `caseflow/api.py` | FastAPI: `POST /v2/cases` (agent team, returns the agent conversation), `POST /v2/approvals/{id}`, `POST /v1/cases`, `GET/POST /v1/approvals`, `POST /v1/reviews`, `GET /v1/reviews/{id}/{manager}`, `POST /v1/reviews/{id}/findings/{fid}`, `POST /v1/reviews/{id}/close`, `POST /v1/events/role-change`, `GET /v1/metrics`, `GET /health`. API-key auth, strict input validation. |
| Salesforce side | `salesforce/` | `CaseFlowCallout` Apex (bulk-safe Queueable, Named Credential, `WITH USER_MODE`), its test class, and setup steps. |

## Run it

```bash
pip install -r requirements.txt
python scripts/run_demo.py          # trains, evaluates, replays 300 cases, writes reports/
python scripts/run_agents.py        # the 15-agent team, with injected failures and transcripts
pytest -q                           # 20 tests
CASEFLOW_API_KEY=change-me uvicorn caseflow.api:app --port 8000
```

Live org: set `SF_USERNAME`, `SF_PASSWORD`, `SF_TOKEN`, `SF_DOMAIN`, `CASEFLOW_LIVE=1` and follow `salesforce/SETUP.md`.

## Design choices

- **AI recommends, policy and people decide.** The ML model only classifies. Access decisions come from admin-maintained rules, and anything medium or high risk waits for named approvers.
- **Time-limited by default.** Every grant has an expiry date, so temporary access never lingers.
- **Fail safe.** Low confidence, unknown users, frozen accounts and service outages all fall back to a human queue; nothing is lost.
- **Joiner, mover, leaver covered.** Joiners via access requests, movers via role-change events, leavers via offboarding, plus a quarterly review to catch anything that drifted.
- **Measure everything.** Outcomes, approvals and time saved are reported so the team can decide what to automate next.

## Limitations and next steps

- Synthetic data: accuracy on real cases must be validated on a labelled sample from the team's history.
- An LLM could replace the classifier for long or unusual cases; the same confidence routing and policy gate would stay in front of it.
- Approvals are API-based; next step is a Slack or Lightning approval screen.
- Agentforce: the same agents map naturally to Agentforce topics and actions, with this service as the action backend.
