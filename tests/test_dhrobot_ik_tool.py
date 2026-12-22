"""The tool of a DH robot is applied once by the inverse kinematics and hessiane."""

import numpy as np
import numpy.testing as nt
import pytest
from spatialmath import SE3

import roboticstoolbox as rtb
from tests import requires_compiled, skip_no_qp

SOLVERS = [
    pytest.param("ikine_LM", {}, id="ikine_LM"),
    pytest.param("ikine_NR", {"pinv": True}, id="ikine_NR"),
    pytest.param("ikine_GN", {"pinv": True}, id="ikine_GN"),
    pytest.param("ikine_QP", {}, marks=skip_no_qp, id="ikine_QP"),
    pytest.param("ik_LM", {}, marks=requires_compiled, id="ik_LM"),
    pytest.param("ik_NR", {}, marks=requires_compiled, id="ik_NR"),
    pytest.param("ik_GN", {}, marks=requires_compiled, id="ik_GN"),
]
TOOL = SE3(0.05, -0.02, 0.1) * SE3.RPY(0.3, -0.2, 0.4)


def panda():
    # this model has a tool, the transform from the flange to the hand
    return rtb.models.DH.Panda()


def puma():
    robot = rtb.models.DH.Puma560()
    robot.base = SE3(0.2, -0.1, 0.3) * SE3.Rz(0.4)
    robot.tool = TOOL
    return robot


@pytest.mark.parametrize("make, q", [(panda, "qr"), (puma, "qn")])
@pytest.mark.parametrize("solver, options", SOLVERS)
def test_the_solution_gives_the_wanted_pose(make, q, solver, options):
    robot = make()
    q = getattr(robot, q)
    Tep = robot.fkine(q)

    sol = getattr(robot, solver)(Tep, q0=q + 0.05, tol=1e-10, **options)

    assert sol.success
    nt.assert_allclose(robot.fkine(sol.q).A, Tep.A, atol=1e-4)


# ikine_LM of a DHRobot has no tool argument
@pytest.mark.parametrize("solver, options", SOLVERS[1:])
def test_an_explicit_tool_replaces_the_tool_of_the_robot(solver, options):
    robot = panda()
    q = robot.qr
    # the pose of a different tool on the same flange
    Tep = robot.fkine(q) * robot.tool.inv() * TOOL

    sol = getattr(robot, solver)(Tep, q0=q + 0.05, tol=1e-10, tool=TOOL, **options)

    assert sol.success
    robot.tool = TOOL
    nt.assert_allclose(robot.fkine(sol.q).A, Tep.A, atol=1e-4)


@pytest.mark.parametrize("make, q", [(panda, "qr"), (puma, "qn")])
def test_hessiane_matches_differences_of_jacob0(make, q):
    robot = make()
    q = getattr(robot, q) + 0.1
    step = 1e-6
    H0 = np.stack(
        [
            (robot.jacob0(q + dq) - robot.jacob0(q - dq)) / (2 * step)
            for dq in step * np.eye(robot.n)
        ]
    )
    # hessian0, with its columns expressed in the end-effector frame
    to_ee = np.kron(np.eye(2), robot.fkine(q).R.T)

    nt.assert_allclose(robot.hessiane(q), to_ee @ H0, atol=1e-7)
