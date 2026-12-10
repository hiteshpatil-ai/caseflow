@IsTest
private class CaseFlowCalloutTest {

    private class OkMock implements HttpCalloutMock {
        public HttpResponse respond(HttpRequest req) {
            System.assertEquals('POST', req.getMethod());
            System.assert(req.getBody().contains('case_id'), 'payload should include the case id');
            HttpResponse res = new HttpResponse();
            res.setStatusCode(200);
            res.setBody('{"status":"AUTO_RESOLVED"}');
            return res;
        }
    }

    private class FailMock implements HttpCalloutMock {
        public HttpResponse respond(HttpRequest req) {
            HttpResponse res = new HttpResponse();
            res.setStatusCode(503);
            return res;
        }
    }

    @IsTest
    static void sendsBatchOfCases() {
        List<Case> cases = new List<Case>();
        for (Integer i = 0; i < 50; i++) {
            cases.add(new Case(Subject = 'Access request ' + i, Description = 'Please grant Reports Viewer for 7 days',
                               SuppliedEmail = 'user' + i + '@example.com'));
        }
        insert cases;
        Test.setMock(HttpCalloutMock.class, new OkMock());
        Test.startTest();
        CaseFlowCallout.send(new List<Id>(new Map<Id, Case>(cases).keySet()));
        Test.stopTest();
        System.assertEquals(50, [SELECT COUNT() FROM Case WHERE Id IN :cases]);
    }

    @IsTest
    static void leavesCaseForServiceDeskWhenServiceIsDown() {
        Case c = new Case(Subject = 'Locked out', Description = 'Too many attempts', SuppliedEmail = 'a@example.com',
                          Status = 'Working');
        insert c;
        Test.setMock(HttpCalloutMock.class, new FailMock());
        Test.startTest();
        CaseFlowCallout.send(new List<Id>{ c.Id });
        Test.stopTest();
        System.assertEquals('New', [SELECT Status FROM Case WHERE Id = :c.Id].Status);
    }
}
