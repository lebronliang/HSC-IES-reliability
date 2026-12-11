# Input Data Dictionary

All paths below are relative to `data/`. Tables contain data records only;
explanations and units are documented here. Runtime inputs are the NPZ cases,
not the CSV views.

## Network topology

| File | Fields and interpretation |
| --- | --- |
| `topology/gas_edges.csv`, `topology/power_edges.csv` | `edge_id`: edge identifier; `from_node`, `to_node`: directed endpoints; `length_km`: length in km; `base_capacity`: original base capacity before resource, state, and operational adjustments |
| `topology/gas_nodes.csv`, `topology/power_nodes.csv` | `node_role`: physical, virtual source, or virtual sink; `terminal_user`: terminal-load indicator |
| `topology/gas_power_couplings.csv` | `gas_user`: generator fuel node; `power_bus`: coupled electrical bus; `coefficient`: fuel consumption in thousand cubic metres per MWh |
| `topology/node_mapping.csv` | Node identifiers, aliases, and types |
| `topology/bn_nodes.csv`, `topology/bn_edges.csv` | Fixed Bayesian-network nodes and directed dependencies used for fitting; edge influence fields describe structural-selection evidence, not monthly predicted reliability |
| `topology/*_adjacency.npy` | Binary directed adjacency matrix, including virtual nodes |
| `topology/*_node_ids.npy` | Node order for the rows and columns of the matching adjacency matrix |

The physical networks contain 18 gas nodes and 24 power buses. Gas virtual
source/sink identifiers are 0/60; power identifiers are 0/32. Virtual nodes
are not counted as physical nodes. Generator fuel nodes are distinguished
from terminal gas users by the coupling table.

The raw `base_capacity` fields use thousand cubic metres for gas and MWh for
electricity in the original base-input convention. The solver converts and
adjusts them before dispatch. They are not final operating flows or direct
MW limits. Adjacency matrices encode connectivity only, not capacity.

## Demand and resource tables

| File | Fields and interpretation |
| --- | --- |
| `tables/actions.csv` | Candidate joint tariff combinations indexed by `action_id`; not learned policy decisions |
| `tables/gas_monthly_demand.csv` | `user_id`, `month`, `demand`; baseline gas demand in thousand cubic metres, including generator fuel demand |
| `tables/power_monthly_demand.csv` | `user_id`, `month`, `demand`; baseline electricity demand in MWh |
| `tables/price_demand_response.csv` | Action-, domain-, user-, and month-specific price factors, response multipliers, baseline and controlled demand, demand reductions, elasticity, and service priority |
| `tables/renewable_profiles.csv` | Wind and solar inputs; wind speed in m/s, irradiance in kWh/m2/day, and dimensionless capacity factors |
| `tables/monthly_resource_factors.csv` | Dimensionless monthly resource multipliers |
| `tables/intraday_profiles.csv` | Within-day relative load and wind profiles indexed by period |
| `tables/service_priorities.csv` | User service-priority settings |

`price_factor`, `demand_multiplier`, and reduction fractions are dimensionless.
Demand quantities retain the units of their energy domain.
`is_internal_conversion` distinguishes generator fuel from terminal demand.
Baseline demand inputs should not be confused with accumulated delivered
energy reported for a representative operating trajectory.

## Equipment, service, and valuation parameters

| File | Fields and interpretation |
| --- | --- |
| `tables/storage_parameters.csv` | Power capacity in MW, energy capacity in MWh, and dimensionless conversion efficiencies and state-of-charge ratios |
| `tables/coupling_assets.csv` | Gas-electricity conversion and coupling-asset parameters |
| `tables/component_transition_probabilities.csv` | `component`, `from_state`, `to_state`, and transition `probability` |
| `tables/node_failure_parameters.csv` | Domain/node identifiers, disruption probability, and disrupted-capacity factor |
| `tables/reliability_targets.csv` | Month, service indicator, and target probability |
| `tables/capacity_parameters.csv` | Capacity-adjustment parameters and values |
| `tables/cost_parameters.csv` | Resource and loss valuation coefficients; unit conventions are encoded in parameter names and the cost calculation |

`initial_soc_ratio` is retained as an original configuration field. The current
physical model initializes storage at `min_soc_ratio`; it does not create free
initial usable energy. The operational rule is implemented in the storage code.

## Runtime case format

`cases/A000.npz` through `cases/A026.npz` contain complete action-specific
inputs. Load arrays with `numpy.load(path, allow_pickle=False)`.
`code/dataset_io.py` uses `code/config/case_schemas/` to reconstruct model
objects. `code/config/data_manifest.json` verifies the NPZ and schema hashes.

The data directory contains no learned weights, fitted probabilities, or
monthly evaluation outputs. Small regression fixtures under `code/` are
test-only examples and are not inputs to the study pipeline.
