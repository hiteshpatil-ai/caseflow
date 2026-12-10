/**
 * Sends newly created IT / access cases to the CaseFlow service.
 *
 * Called from a record-triggered Flow (Case, after save, on create, filtered to the IT Support
 * record type) through an Invocable Action. The HTTP callout runs in a Queueable so it never
 * blocks the user's save, and it is bulk-safe: one job handles the whole batch of cases.
 *
 * Endpoint and API key live in the Named Credential "CaseFlow" (never hard-coded).
 */
public with sharing class CaseFlowCallout implements Queueable, Database.AllowsCallouts {

    private final List<Id> caseIds;

    public CaseFlowCallout(List<Id> caseIds) {
        this.caseIds = caseIds;
    }

    @InvocableMethod(label='Send Case to CaseFlow' description='Triage and automate a new IT/access case')
    public static void send(List<Id> caseIds) {
        if (caseIds == null || caseIds.isEmpty()) {
            return;
        }
        System.enqueueJob(new CaseFlowCallout(caseIds));
    }

    public void execute(QueueableContext ctx) {
        // Respect sharing and field-level security for the integration user.
        List<Case> cases = [
            SELECT Id, Subject, Description, SuppliedEmail, Contact.Email, CreatedBy.Email
            FROM Case
            WHERE Id IN :caseIds
            WITH USER_MODE
        ];
        List<Case> failed = new List<Case>();
        for (Case c : cases) {
            String requester = c.Contact?.Email != null ? c.Contact.Email
                             : (c.SuppliedEmail != null ? c.SuppliedEmail : c.CreatedBy.Email);
            Map<String, Object> payload = new Map<String, Object>{
                'case_id' => String.valueOf(c.Id),
                'subject' => c.Subject == null ? '' : c.Subject,
                'description' => c.Description == null ? '' : c.Description,
                'requester_email' => requester
            };
            HttpRequest req = new HttpRequest();
            req.setEndpoint('callout:CaseFlow/v1/cases');
            req.setMethod('POST');
            req.setHeader('Content-Type', 'application/json');
            req.setHeader('X-API-Key', '{!$Credential.CaseFlow.ApiKey}');
            req.setBody(JSON.serialize(payload));
            req.setTimeout(20000);
            try {
                HttpResponse res = new Http().send(req);
                if (res.getStatusCode() != 200) {
                    failed.add(new Case(Id = c.Id, Status = 'New'));
                }
            } catch (CalloutException e) {
                // Service unavailable: leave the case for the service desk instead of losing it.
                failed.add(new Case(Id = c.Id, Status = 'New'));
            }
        }
        if (!failed.isEmpty()) {
            update as user failed;
        }
    }
}
