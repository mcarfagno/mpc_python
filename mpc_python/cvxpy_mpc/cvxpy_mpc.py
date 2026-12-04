from __future__ import annotations

import pathlib

import cvxpy as opt
import numpy as np
import numpy.typing as npt
import yaml


def _deep_merge(base: dict, overrides: dict) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class MPC:
    def __init__(
        self,
        config: str | pathlib.Path | dict,
        overrides: dict | None = None,
    ) -> None:
        """
        Args:
            config: Path to a YAML file (relative to the package) or a raw dict.
            overrides: Values merged into the `controller` section, e.g.
                {"prediction": {"horizon_time": 4.0}, "weights": {"state_cost": [...]}}
        """
        if isinstance(config, (str, pathlib.Path)):
            path = pathlib.Path(config)
            if not path.is_absolute():
                path = pathlib.Path(__file__).parent.parent / config
            with open(path) as f:
                config_data = yaml.safe_load(f)
        else:
            config_data = config

        vehicle_config = config_data["model"]["vehicle"]
        controller_config = _deep_merge(config_data["controller"], overrides or {})
        prediction_config = controller_config["prediction"]
        weights_config = controller_config["weights"]
        obstacle_config = controller_config["obstacle"]

        self._state_dim: int = 4
        self._control_dim: int = 2

        self.wheelbase: float = vehicle_config["wheelbase"]
        self.width: float = vehicle_config["width"]
        self.max_speed: float = vehicle_config["max_speed"]
        self.max_acc: float = vehicle_config["max_acc"]
        self.max_d_acc: float = vehicle_config["max_d_acc"]
        self.max_steer: float = vehicle_config["max_steer"]
        self.max_d_steer: float = vehicle_config["max_d_steer"]

        self.dt: float = prediction_config["timestep"]
        # N, the number of prediction steps.
        self.horizon: int = int(prediction_config["horizon_time"] / self.dt)

        expected_sizes = {
            "state_cost": self._state_dim,
            "final_state_cost": self._state_dim,
            "input_cost": self._control_dim,
            "input_rate_cost": self._control_dim,
        }
        for name, size in expected_sizes.items():
            if len(weights_config[name]) != size:
                raise ValueError(f"weights.{name} should have {size} elements")

        # NOTE: sum_squares(Q^½ e) = e^T Q e, the same cost as quad_form(e, Q).
        # CVXPY's DPP rules accept sum_squares of such an expression, but not quad_form.
        self.q_matrix = np.sqrt(np.diag(weights_config["state_cost"]))
        self.qf_matrix = np.sqrt(np.diag(weights_config["final_state_cost"]))
        self.r_matrix = np.sqrt(np.diag(weights_config["input_cost"]))
        self.rr_matrix = np.sqrt(np.diag(weights_config["input_rate_cost"]))

        self._slack_penalty: float = obstacle_config["slack_penalty"]
        self._vehicle_buffer: float = (
            self.width / 2.0 + obstacle_config["safety_margin"]
        )
        track_config = controller_config.get("track", {})
        self.track_half_width: float = float(track_config.get("half_width") or 0.0)
        # With no lane, use a far-away bound.
        self.track_inner: float = (
            max(self.track_half_width - self._vehicle_buffer, 0.0)
            if self.track_half_width > 0.0
            else 1000.0
        )

        # CVXPY vars
        self._states: opt.Variable = opt.Variable(
            (self._state_dim, self.horizon + 1), name="states"
        )
        self._controls: opt.Variable = opt.Variable(
            (self._control_dim, self.horizon), name="actions"
        )

        # CVXPY params (placeholder for run-time data)
        self._initial_state: opt.Parameter = opt.Parameter(self._state_dim, name="x0")
        self._last_command: opt.Parameter = opt.Parameter(
            self._control_dim, name="last_applied_command"
        )

        self._A_params: list[opt.Parameter] = [
            opt.Parameter((self._state_dim, self._state_dim), name=f"A_{k}")
            for k in range(self.horizon)
        ]
        self._B_params: list[opt.Parameter] = [
            opt.Parameter((self._state_dim, self._control_dim), name=f"B_{k}")
            for k in range(self.horizon)
        ]
        self._C_params: list[opt.Parameter] = [
            opt.Parameter(self._state_dim, name=f"C_{k}") for k in range(self.horizon)
        ]

        # Reference params (DPP-compliant placeholders)
        # see https://www.cvxpy.org/tutorial/dpp/index.html
        self._cos_reference = opt.Parameter(self.horizon + 1)
        self._sin_reference = opt.Parameter(self.horizon + 1)
        self._along_reference = opt.Parameter(self.horizon + 1)
        self._cross_reference = opt.Parameter(self.horizon + 1)
        self._velocity_reference = opt.Parameter(self.horizon + 1)
        self._heading_reference = opt.Parameter(self.horizon + 1)

        # Corridor params: allowed cross-track error interval at each step.
        self._lateral_lower = opt.Parameter(self.horizon + 1, name="lat_lo")
        self._lateral_upper = opt.Parameter(self.horizon + 1, name="lat_hi")
        # Last corridor bounds, kept for visualization only
        self.lateral_bounds: npt.NDArray[np.float64] | None = None

        # Slack variables:
        # a hard constraint is a promise the solver MUST keep. If an obstacle pops up too close
        # (or the corridor gets narrower than the car) there is no feasible solution and the
        # solver just gives up :(
        # A slack s >= 0 lets the constraint bend instead of break, at a price:
        #
        #   hard:  e_k <= upper[k]
        #   soft:  e_k <= upper[k] + s_k     and we add  rho * s_k  to the cost
        #
        # Why rho * s and not rho * s^2? With a quadratic penalty a tiny violation is almost free,
        # so the solver would ALWAYS cut corners a bit. A linear penalty has a constant price per
        # meter, so with rho big enough the soft solution is *exactly* the hard one whenever that
        # exists ("exact penalty"). That's why slack_penalty in mpc.yaml is huge.
        self._corridor_slack: opt.Variable = opt.Variable(
            self.horizon + 1, nonneg=True, name="corridor_slacks"
        )
        self._previous_command: npt.NDArray[np.float64] | None = None
        self._previous_trajectory: npt.NDArray[np.float64] | None = None

        # build the problem ONCE
        self._problem: opt.Problem = self._make_mpc_problem()

    def _compute_linear_model_matrices(
        self,
        x_bar: npt.NDArray[np.float64],
        u_bar: npt.NDArray[np.float64],
    ) -> tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
    ]:
        """
        Kinematic bicycle model, reference point at the rear axle (no tire slip):

            x' = f(x, u) = [v cos(θ), v sin(θ), a, v tan(δ) / L]
            with x = [x, y, v, θ], u = [a, δ]

        First-order Taylor expansion around (x̄, ū), A = df/dx, B = df/du,
        discretized with forward Euler:

            x_{k+1} ≈ x_k + dt [ f(x̄, ū) + A (x_k - x̄) + B (u_k - ū) ]
                    = A_lin x_k + B_lin u_k + C_lin

            A_lin = I + dt A,  B_lin = dt B,  C_lin = dt (f(x̄, ū) - A x̄ - B ū)
        """
        v = x_bar[2]
        theta = x_bar[3]

        a = u_bar[0]
        delta = u_bar[1]

        ct = np.cos(theta)
        st = np.sin(theta)
        cd = np.cos(delta)
        td = np.tan(delta)

        A = np.zeros((self._state_dim, self._state_dim))
        A[0, 2] = ct
        A[0, 3] = -v * st
        A[1, 2] = st
        A[1, 3] = v * ct
        A[3, 2] = td / self.wheelbase
        A_lin = np.eye(self._state_dim) + self.dt * A

        B = np.zeros((self._state_dim, self._control_dim))
        B[2, 0] = 1
        B[3, 1] = v / (self.wheelbase * cd**2)
        B_lin = self.dt * B

        f_xu = np.array([v * ct, v * st, a, v * td / self.wheelbase]).reshape(
            self._state_dim, 1
        )
        C_lin = (
            self.dt
            * (
                f_xu
                - np.dot(A, x_bar.reshape(self._state_dim, 1))
                - np.dot(B, u_bar.reshape(self._control_dim, 1))
            ).flatten()
        )
        return A_lin, B_lin, C_lin

    def _cross_track_error(self, k: int) -> opt.Expression:
        # XY tracking does NOT make much sense in autonomous driving...
        # Instead we care how much off to the side we are w.r.t the track
        #
        # The standard cross-track and along-track errors are calculated
        # by projecting position errors onto the track point:
        # Here is the CTE:
        #                   + e
        #                   |
        #                   n = (-sinθ, cosθ)
        #                   |
        #                   * p  (vehicle)
        #                  /|
        #                 / |  e = cross-track error
        #                /  |
        #   ============*---+---------------->  t = (cosθ, sinθ)
        #              p_ref
        #                   |
        #                   - e
        #
        #
        # So e = n · (p - p_ref)  = -sinθ (x - x_ref) + cosθ (y - y_ref)
        #   = [-sinθ · x + cosθ · y]   -   [-sinθ · x_ref + cosθ · y_ref]
        #     ─────────────────────         ─────────────────────────────
        #     states (decision vars)        _cross_reference[k], a parameter
        #                                   precomputed once in solve()
        # where + to the left of the path, - to the right
        return (
            -self._sin_reference[k] * self._states[0, k]
            + self._cos_reference[k] * self._states[1, k]
            - self._cross_reference[k]
        )

    def _along_track_error(self, k: int) -> opt.Expression:
        # Same projection as the CTE, but onto the tangent t instead of n.
        return (
            self._cos_reference[k] * self._states[0, k]
            + self._sin_reference[k] * self._states[1, k]
            - self._along_reference[k]
        )

    def _tracking_error(self, k: int) -> opt.Expression:
        return opt.vstack(
            [
                self._along_track_error(k),
                self._cross_track_error(k),
                self._states[2, k] - self._velocity_reference[k],
                self._states[3, k] - self._heading_reference[k],
            ]
        )

    def _make_mpc_problem(self) -> opt.Problem:

        cost = 0
        constraints = []

        # Initial state
        constraints += [self._states[:, 0] == self._initial_state]

        # Kinematic constraints
        # Note each step uses the LTV matrix for that step
        for k in range(self.horizon):
            constraints += [
                self._states[:, k + 1]
                == self._A_params[k] @ self._states[:, k]
                + self._B_params[k] @ self._controls[:, k]
                + self._C_params[k]
            ]

        # Tracking cost.
        for k in range(1, self.horizon):
            cost += opt.sum_squares(self.q_matrix @ self._tracking_error(k))

        # Terminal cost.
        cost += opt.sum_squares(self.qf_matrix @ self._tracking_error(self.horizon))

        # Control effort cost.
        cost += opt.sum_squares(self.r_matrix @ self._controls)

        # Control rate.
        # put the command applied last cycle in front of the plan,
        # so the first step is penalized and limited exactly like all the others.
        #   u_ext = [u_last, u_0, u_1, ..., u_{N-1}]   ->   du_k = u_k - u_{k-1}
        u_ext = opt.hstack(
            [
                opt.reshape(self._last_command, (self._control_dim, 1), order="F"),
                self._controls,
            ]
        )
        du = opt.diff(u_ext, axis=1)
        cost += opt.sum_squares(self.rr_matrix @ du)

        # Corridor constraint (lane edges AND obstacles):
        # obstacle avoidance |p - p_obs| > R is non-convex :(
        # Instead, in the path frame an obstacle simply blocks one side of the lane,
        # so we only need to bound the cross-track error at each step:
        #
        #   +e  upper[k]  ------------------------------------  left lane edge
        #                               ________
        #                              |        |              lower[k] raised to
        #   ===== path ================|========|============   obstacle edge + clearance
        #                              | (obs)  |
        #   -e  lower[k]  -------------          -----------  right lane edge
        #
        #   (obstacle on the right of / on the path -> pass left, otherwise pass right)
        #
        # Hard Constraint:  lower[k] <= e_k <= upper[k]
        # Soft Constraint:  lower[k] - slack[k] <= e_k <= upper[k] + slack[k]
        # The bounds are computed in solve(). Step 0 is the measured state, so we skip it.
        for k in range(1, self.horizon + 1):
            cross_track_error = self._cross_track_error(k)
            constraints += [
                cross_track_error >= self._lateral_lower[k] - self._corridor_slack[k],
                cross_track_error <= self._lateral_upper[k] + self._corridor_slack[k],
            ]
        cost += self._slack_penalty * opt.sum(self._corridor_slack)

        # State bounds
        constraints += [opt.abs(self._states[2, :]) <= self.max_speed]

        # Actuation bounds
        constraints += [opt.abs(self._controls[0, :]) <= self.max_acc]
        constraints += [opt.abs(self._controls[1, :]) <= self.max_steer]

        # Actuation rate bounds
        constraints += [opt.abs(du[0, :]) <= self.max_d_acc * self.dt]
        constraints += [opt.abs(du[1, :]) <= self.max_d_steer * self.dt]

        return opt.Problem(opt.Minimize(cost), constraints)

    def solve(
        self,
        initial_state: npt.NDArray[np.float64] | list[float],
        target: npt.NDArray[np.float64],
        verbose: bool = False,
        max_iter: int = 1,
        tolerance: float = 1e-2,
        obstacle: tuple[float, float, float, float, float] | None = None,
    ) -> tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64]]:
        """
        Args:
            initial_state: Measured state [x, y, v, heading].
            target: Reference trajectory (4, N+1) with rows [x, y, v, heading].
            verbose: Print solver output.
            max_iter: Maximum number of linearize-and-solve iterations.
            tolerance: Stop iterating when the trajectory changes less than this
                (only matters when max_iter > 1).
            obstacle: Closest obstacle [x, y, radius, vx, vy], or None.

        Returns:
            Optimal states (4, N+1), or None if the solver failed, and controls (2, N).
        """
        assert len(initial_state) == self._state_dim
        assert target.shape == (self._state_dim, self.horizon + 1)

        self._set_reference(initial_state, target)
        self._set_corridor(target, obstacle)

        # Successive linearization (aka sequential convex programming):
        # the car is non-linear (sin, cos, tan everywhere...) but a QP only speaks linear,
        # so we have to linearize. The naive way is to do it ONCE around the current state and
        # pretend the dynamics stay like that for the whole horizon: fine on a straight,
        # completely wrong a couple of seconds into a sharp turn. The further we look ahead,
        # the worse the prediction gets.
        #
        # Instead:
        #   1. guess the whole future trajectory (states AND controls)
        #   2. linearize around *each step* of the guess -> one A_k, B_k, C_k per step (LTV)
        #   3. solve the QP
        #   4. the solution becomes the new guess, back to 2 until it stops changing
        #
        # The linear model is only good close to the guess, and nothing here forces the new
        # solution to stay close (no trust region), so in theory this can oscillate.
        # In practice it's fine as long as the guess is good... and we have a very good one:
        #
        # Real-Time Iteration (RTI, Diehl et al.): last cycle's plan shifted by one step is
        # already almost the answer, so ONE linearize-and-solve per control cycle is usually
        # enough. The iterations get spread over time instead of done all at once.
        # Try max_iter=3: you'll get basically the same trajectory, almost 2x slower.
        x_guess, u_guess = self._initial_guess(initial_state, target)
        for _ in range(max_iter):
            self._set_linear_models(x_guess, u_guess)
            self._problem.solve(
                solver=opt.OSQP,
                enforce_dpp=True,
                verbose=verbose,
                canon_backend=opt.SCIPY_CANON_BACKEND,
                warm_start=True,
                eps_abs=1e-3,
                eps_rel=1e-3,
            )
            if self._problem.status not in (opt.OPTIMAL, opt.OPTIMAL_INACCURATE):
                return self._emergency_brake(initial_state)

            new_x = np.array(self._states.value)
            new_u = np.array(self._controls.value)
            converged = np.max(np.abs(new_x - x_guess)) < tolerance
            x_guess, u_guess = new_x, new_u
            if converged:
                break

        # Keep the plan as next initial guess
        self._previous_trajectory = x_guess
        self._previous_command = u_guess
        return np.copy(x_guess), np.copy(u_guess)

    def _set_reference(
        self,
        initial_state: npt.NDArray[np.float64] | list[float],
        target: npt.NDArray[np.float64],
    ) -> None:
        self._initial_state.value = np.array(initial_state)
        self._last_command.value = (
            self._previous_command[:, 0]
            if self._previous_command is not None
            else np.zeros(self._control_dim)
        )

        x_ref, y_ref, v_ref, theta_ref = target
        cos_values = np.cos(theta_ref)
        sin_values = np.sin(theta_ref)
        self._cos_reference.value = cos_values
        self._sin_reference.value = sin_values
        # reference parts of the along/cross-track errors (see _cross_track_error)
        self._along_reference.value = cos_values * x_ref + sin_values * y_ref
        self._cross_reference.value = -sin_values * x_ref + cos_values * y_ref
        self._velocity_reference.value = v_ref
        self._heading_reference.value = theta_ref

    def _set_corridor(
        self,
        target: npt.NDArray[np.float64],
        obstacle: tuple[float, float, float, float, float] | None,
    ) -> None:
        # Corridor bounds on the cross-track error. They only depend on the
        # reference and the obstacle, not on the linearization guess, so fill them once per solve.
        # This is the same idea as track limits in MPCC (Liniger et al.) and the
        # lateral bounds in Apollo's piecewise-jerk path optimizer.
        lower = np.full(self.horizon + 1, -self.track_inner)
        upper = np.full(self.horizon + 1, self.track_inner)
        if obstacle is not None:
            x_ref, y_ref = target[0], target[1]
            cos_values, sin_values = np.cos(target[3]), np.sin(target[3])
            obstacle_x, obstacle_y, obstacle_radius, obstacle_vx, obstacle_vy = obstacle
            # Predict where the obstacle will be at each step of the horizon
            t = np.arange(self.horizon + 1) * self.dt
            obs_x = obstacle_x + obstacle_vx * t
            obs_y = obstacle_y + obstacle_vy * t
            # Obstacle position in the path frame of each reference point,
            # s along the path and d to the side (same projection as the CTE)
            s_obs = cos_values * (obs_x - x_ref) + sin_values * (obs_y - y_ref)
            d_obs = -sin_values * (obs_x - x_ref) + cos_values * (obs_y - y_ref)
            # The obstacle is treated as a box in the path frame: approximate but convex.
            # It assumes the vehicle stays near reference point k and that the path is
            # nearly straight around the obstacle (path coordinates stretch on curves).
            # The clearance margin and the slack absorb these errors.
            clearance = obstacle_radius + self._vehicle_buffer
            alongside = np.abs(s_obs) < clearance
            if alongside.any():
                # Convention: an obstacle on the right of (or exactly on) the path
                # is passed on the left, otherwise on the right.
                if d_obs[alongside].mean() <= 0.0:
                    lower[alongside] = np.maximum(
                        lower[alongside], d_obs[alongside] + clearance
                    )
                else:
                    upper[alongside] = np.minimum(
                        upper[alongside], d_obs[alongside] - clearance
                    )

        self._lateral_lower.value = lower
        self._lateral_upper.value = upper
        self.lateral_bounds = np.vstack((lower, upper))

    def _initial_guess(
        self,
        initial_state: npt.NDArray[np.float64] | list[float],
        target: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        if self._previous_trajectory is None or self._previous_command is None:
            # For first ever guess pretend the vehicle follows the reference perfectly
            return target, np.zeros((self._control_dim, self.horizon))
        # Shift the previous plan left by one step, repeating the last element
        x_guess = np.roll(self._previous_trajectory, -1, axis=1)
        x_guess[:, -1] = self._previous_trajectory[:, -1]
        u_guess = np.roll(self._previous_command, -1, axis=1)
        u_guess[:, -1] = self._previous_command[:, -1]
        # The old plan lives in last cycle's ego frame, but the car has moved since.
        # The linear model only cares about v, θ and δ (never x, y), so it's enough to
        # shift the headings so the guess starts from where we are now.
        x_guess[3, :] += initial_state[3] - x_guess[3, 0]
        x_guess[:, 0] = initial_state
        return x_guess, u_guess

    def _set_linear_models(
        self, x_guess: npt.NDArray[np.float64], u_guess: npt.NDArray[np.float64]
    ) -> None:
        for k in range(self.horizon):
            A_k, B_k, C_k = self._compute_linear_model_matrices(
                x_guess[:, k], u_guess[:, k]
            )
            self._A_params[k].value = A_k
            self._B_params[k].value = B_k
            self._C_params[k].value = C_k

    def _emergency_brake(
        self, initial_state: npt.NDArray[np.float64] | list[float]
    ) -> tuple[None, npt.NDArray[np.float64]]:
        # The optimiser failed! A real vehicle needs a proper recovery behaviour,
        # to keep this simple we just decelerate.
        print("MPC failed -> Emergency braking!")
        emergency_controls = np.zeros((self._control_dim, self.horizon))
        v = initial_state[2]
        for k in range(self.horizon):
            a = -self.max_acc if v > 0 else 0.0
            emergency_controls[0, k] = a
            v = max(0.0, v + a * self.dt)
        self._previous_command = emergency_controls
        # The last plan is no longer consistent with these commands: restart from the reference
        self._previous_trajectory = None
        return None, np.copy(emergency_controls)
