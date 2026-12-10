# Known limitations (simulation-only policy)

* Simulation only. The simulator is a re-engineered quadrotor model whose aerodynamic, motor and
  low-level-controller coefficients are not system-identified for any physical drone. Not ready for physical deployment.
* Collision model is approximate: a crash is registered only when the drone crosses the *current target* gate's
  plane outside the opening but within 0.25 m of the frame extent. Non-target gates are not physical obstacles.
  The configured gate_frame_radius is unused.
* The 31-D actor observation contains only the current gate (no next-gate lookahead); gate-frame collisions on
  transitions between gates remain the dominant failure mode.
* Nominal evaluation has no observation noise, no domain randomisation, no latency and no wind.
* Validation uses 30 tracks (10 per category) from one geometry generator family; the track, not the episode,
  is the unit of generalisation.
* The validation set guided the selection of this checkpoint; validation numbers are therefore optimistic.
  Only the fresh test suite (tracks/final_test_v1, evaluated once after approval) gives an unbiased estimate.
