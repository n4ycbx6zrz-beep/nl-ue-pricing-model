# NL-UE model of the mobility energy service market

Core code and data for the numerical experiments in the manuscript
"Sustainable Energy Transition in Private Vehicles Can Reduce Total Urban Mobility System Energy Efficiency"
(npj Sustainable Mobility and Transport).

## Contents

| File | Description |
|---|---|
| `nl_model.py` | Lower-level NL-UE model (nested logit mode choice, deterministic user equilibrium route choice, MSA with path-set expansion) and the best-response pricing game between the energy service providers (ESP and GSP). It also computes the system performance indicators of Section 4.4. |
| `data/network_edges.xlsx` | Road network of the Nansha case study (24 nodes, 101 links): from node, to node, capacity, length (km) and free-flow time (min) of each link. |
| `data/od_demand_matrix.xlsx` | OD demand, generalized PT cost and PT journey distance (km, taken as the shortest road distance) for the 72 OD pairs between the 9 zones. |

## Requirements

Python 3.9 or later.

```
pip install -r requirements.txt
```

## Usage

```
python nl_model.py --scenario tau45                              # solve one scenario
python nl_model.py --all --workers 4                             # solve all scenarios in parallel
python nl_model.py --fixed-prices 1.22 8.16 --scenario tau45     # evaluate one price pair (r_E, r_G)
python nl_model.py --scenario tau45 --set theta=0.2 sigma_V=0.3  # change parameters
```

`--fixed-prices` solves the traveler equilibrium at the given prices without tolls.

Scenarios:

- `tau65`, `tau45`, `tau25`: electricity tariff of 0.65, 0.45 and 0.25 RMB/kWh.
- `toll1`, `toll2`, `toll3`: congestion pricing Plans 1 to 3. These need the `tau45` result, so run `tau45` first.

Results are written to `output/<scenario>.json`. The `--out` option sets a different output folder.

## Parameters

All model parameters are in `PARAMS` at the top of `nl_model.py`, and the PT operating energy is in `PT_ENERGY`.
