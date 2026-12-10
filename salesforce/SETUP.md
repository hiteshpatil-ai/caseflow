# Connecting CaseFlow to a Salesforce org

Tested shape: Developer Edition or sandbox. Never set this up straight in production.

## 1. Integration user (least privilege)
- Create a user with the **Salesforce Integration** licence (API only).
- Give it one permission set, `CaseFlow_Integration`, with only:
  - Read/Edit on **Case** and Create on **CaseComment**
  - Read on **User**, **UserLogin** (Edit for freezing), **PermissionSetGroup**, **Group**
  - Create on **PermissionSetAssignment** (the "Assign Permission Sets" system permission)
  - "Reset User Passwords and Unlock Users" (only if the password-reset automation is enabled)
- No Modify All Data, no profile changes. Every action is also logged on the CaseFlow side.

## 2. Named Credential
- External Credential `CaseFlow` with a custom header parameter `ApiKey`.
- Named Credential `CaseFlow`, URL = where the service runs (for example `https://caseflow.yourcompany.internal`).
- Grant the integration user's permission set access to the External Credential principal.

## 3. Record-triggered Flow
- Object: **Case**. Trigger: **A record is created**. Optimise for: **Actions and Related Records** (after save).
- Entry condition: `RecordType.DeveloperName = IT_Support` (or Origin = Web/Email for the IT queue).
- Action: **Send Case to CaseFlow** (the `CaseFlowCallout` invocable), passing `{!$Record.Id}`.
- The callout runs asynchronously in a Queueable, so case creation is never slowed down.

## 4. Queues and statuses used
Queues: `IT_Service_Desk`, `IT_Security`, `Access_Engineering`, `Platform_Incidents`.
Case statuses: `Pending Approval`, `Waiting on Requester`, `Closed - Resolved`, `Closed - Not Eligible`, `Closed - Denied`.

## 5. Access policy as Custom Metadata
`config/access_policy.json` maps 1:1 to a Custom Metadata Type `Access_Policy__mdt`:

| Field | Example |
|---|---|
| `Permission_Set_Group__c` | `Data_Export` |
| `Risk__c` | `high` |
| `Approval__c` | `manager_and_owner` |
| `Max_Days__c` | `7` |
| `Eligible_Roles__c` | `Sales Ops;Finance Analyst` |
| `Access_Owner_Email__c` | `security-owner@example.com` |

Admins change who can get what in Setup, with no code change. The service can read it with
`SELECT ... FROM Access_Policy__mdt` at start-up.

## 6. Run the service against the org
```bash
export SF_USERNAME=... SF_PASSWORD=... SF_TOKEN=... SF_DOMAIN=test   # sandbox
export CASEFLOW_LIVE=1 CASEFLOW_API_KEY=long-random-secret
uvicorn caseflow.api:app --host 0.0.0.0 --port 8000
```

## 7. Approvals
`GET /v1/approvals` lists pending requests; `POST /v1/approvals/{id}` records an approver's decision.
In Salesforce this is best surfaced as a Slack/Teams message or a Lightning approval screen that calls
the endpoint. Only listed approvers are accepted, and a requester can never approve their own request.

## 8. Access reviews and role changes
- **Quarterly review:** schedule `POST /v1/reviews?campaign_id=REVIEW-2026-Q4` (for example a Scheduled Flow
  or a cron job). Managers get their list from `GET /v1/reviews/{id}/{manager}`; best surfaced as a Slack
  message or a Lightning screen. `POST /v1/reviews/{id}/close` applies the deadline policy.
- **Role changes:** a record-triggered Flow on **User** (after save, when `UserRoleId` changes) calls
  `POST /v1/events/role-change` with the user's email and new role. Or send the same event from the HR system.
- The integration user also needs Delete on **PermissionSetAssignment** to revoke access, and Read on
  `User.LastLoginDate`.
