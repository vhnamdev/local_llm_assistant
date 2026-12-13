import unittest

from .ssh_audio import AudioSession


class Planner:
    def predict(self,text,arm):return {'skill':'move','args':{'direction':'backward','distance_cm':100}}


class Motion:
    def __init__(self):self.requests=[]
    def request(self,request):
        self.requests.append(request)
        return {'task':{'status':'running'},'motor_backend':'mentorpi_ros2'}


class ConfirmationTests(unittest.TestCase):
    def session(self):
        motion=Motion();session=AudioSession(motion=motion);session.planner=Planner()
        return session,motion

    def test_wrong_or_unverified_direction_cannot_create_confirmation(self):
        session,motion=self.session()
        for text in ('move forward 100 centimeters','forward please'):
            plan=session.plan(text)
            self.assertEqual(plan['status'],'no_action')
            self.assertIsNone(session.pending)
            self.assertNotIn('token',plan)
        self.assertEqual(motion.requests,[])
        with self.assertRaises(ValueError):session.handle({'kind':'confirm','token':'missing','confirmation':'forward 100cm'})
        self.assertEqual(motion.requests,[])

    def test_matching_confirmation_is_single_use_and_expired_plans_reject(self):
        session,motion=self.session();plan=session.plan('move backward 100 centimeters')
        request={'kind':'confirm','token':plan['token'],'confirmation':plan['confirmation']}
        reply=session.handle(request);self.assertEqual(reply['status'],'running')
        self.assertEqual(motion.requests,[{'op':'start','command':{'kind':'move','distance_m':-1.}}])
        with self.assertRaises(ValueError):session.handle(request)
        plan=session.plan('move backward 100 centimeters');session.pending['expires']=0
        with self.assertRaises(ValueError):session.handle({'kind':'confirm','token':plan['token'],'confirmation':plan['confirmation']})
        self.assertEqual(len(motion.requests),1)


if __name__=='__main__':unittest.main()
