'''
R(t) feedback drives context belief updates: B(y(t)|R_t, R_{t-1}...)
Surprise signals emerge from prediction errors about these rewards
Context tracking learns the statistical structure of success/failure patterns


Reward = +1: "Safe navigation decision"
Null = 0 "Incorrect but non-catastrophic"
Punishment = -1: "Collision avoidance violation" or "Traffic rule violation"

Utility funtion learns to minimize surprise and maximize safety

'''

# adaptive_bayesian_driver/models/learner.py
def get_feedback(self, action: str, correct: str, dangerous: bool) -> int:
    if action == correct:
        return +1
    if dangerous:           # ran the red-flagged fork
        return -1
    return 0