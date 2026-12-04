# Navigation Behavior Evaluation

## Implementation

A navigation metrics module was developed and integrated into the existing simulation environment to evaluate robot movement independently of the underlying policy architecture.

The module measures:

Task approach rate using Manhattan distance

Task visitation frequency

Task occupancy percentage

Unique grid cells visited

Spatial occupancy heatmaps

The simulation's hardcoded iteration count was also corrected to respect the configured episode length.

## Experimental Setup

- Map sizes: 40×40, 60×60, and 100×100
- Number of robots: 15
- Episode length: 200 steps
- Random seeds: 0–5
- Total experiments: 18
- Policy: Random baseline

## Results

| Metric               |  40×40 |  60×60 | 100×100 |
| -------------------- | -----: | -----: | ------: |
| Approach rate (%)    |  40.50 |  36.59 |   34.26 |
| Task visits          |   7.00 |   4.67 |    1.50 |
| Task occupancy (%)   |   1.58 |   0.85 |    0.52 |
| Unique cells visited | 475.50 | 535.33 |  589.67 |
| Map coverage (%)     |  29.72 |  14.87 |    5.90 |

## Discussion

Although robots visited more unique cells in larger environments, their proportional map coverage and task visitation frequency decreased. Average task visits declined by approximately 79% between the 40×40 and 100×100 environments.

These results establish a random-policy baseline against which reactive, recurrent, and communication-based policies can be evaluated.

## Limitations

Robot density decreases as map size increases because the number of robots is held constant. Map coverage includes non-walkable cells in its denominator. The approach metric does not account for obstacle-induced detours and currently reports zero when no eligible movements occur.

The trained policies have not yet been evaluated using these metrics.
