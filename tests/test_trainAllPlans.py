# Tests for the run lists of scripts/trainAllPlans.py; they only build command lines and train nothing
from scripts.trainAllPlans import buildPlanCommands, defaultPlans


# Every Phase 2 run is a module call, and Plan B's long teacher and student get twice the epochs under their own labels
def testPhaseTwoCommands():
    for planLetter in defaultPlans:
        for runLabel, arguments in buildPlanCommands(planLetter, 50, 0, "runs", None, phase=2):
            assert arguments[0] == "-m" and runLabel
    weatherRuns = dict(buildPlanCommands("B", 50, 0, "runs", None, phase=2))
    teacherArguments = weatherRuns["weather-teacher-100ep-fold0"]
    assert teacherArguments[teacherArguments.index("--epochs") + 1] == "100" and "teacher-100ep" in teacherArguments
    lambdaArguments = weatherRuns["weather-lambda0-fold0"]
    assert lambdaArguments[lambdaArguments.index("--epochs") + 1] == "50"


# Phase 1 is still the default and unchanged: one baseline run for Plan A
def testPhaseOneIsDefault():
    assert [runLabel for runLabel, _ in buildPlanCommands("A", 50, 0, "runs", None)] == ["underwater-baseline-50ep"]
