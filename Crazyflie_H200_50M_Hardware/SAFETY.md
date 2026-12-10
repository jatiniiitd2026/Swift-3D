# Hardware safety gates

A policy that works in this simulator is **not automatically safe to fly**. The paper's successful
sim-to-real transfer depended on accurate platform-specific dynamics, onboard state estimation and
real-world residual modelling. Do not skip those steps.

Before connecting a trained policy to a physical aircraft:

1. Calibrate mass, inertia, motor/propeller thrust map, motor lag, battery behaviour and body-rate loop.
2. Verify simulator predictions against logged low-risk real flights.
3. Measure the physical gate map and coordinate frames precisely.
4. Validate the onboard estimator and the 31-D observation construction offline from recorded logs.
5. Replay recorded observations through the exported policy and inspect every command.
6. Run software-in-the-loop and then hardware-in-the-loop tests.
7. Begin tethered / protected low-speed testing with conservative body-rate and thrust limits.
8. Use an independent pilot takeover / kill mechanism and a flight-controller failsafe.
9. Expand the envelope gradually only after logged data show acceptable state-estimation, tracking and
   model errors.
10. Collect real-world residual data and fine-tune in simulation before attempting racing speeds.

The provided `hardware.PolicyRuntime` deliberately does not access ESCs, serial ports or motor outputs.
It only computes high-level collective-thrust and body-rate requests.
